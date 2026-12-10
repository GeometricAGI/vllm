# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer split prefill over an fp8 KV cache (VLLM_FLASHINFER_FP8KV_SPLIT_PREFILL).

The regular prefill path reads every key, including the step's own new tokens,
from the paged fp8 cache. The split runs the new tokens against their own bf16
keys and values and only the earlier chunks against the fp8 cache, merged by
log-sum-exp. Each batch below runs through the real metadata builder and
``FlashInferImpl.forward`` twice (flag off, flag on) and is checked against
three float32 references:

* ``ref_bf16``: every key and value in bf16 (no fp8 cache at all);
* ``ref_split``: earlier context fp8-rounded, new tokens bf16 (what the split
  computes exactly);
* ``ref_served``: everything fp8-rounded (what the regular path computes).

Decode rows (spec-decode verify steps, q_len = 4) must be bit-identical with
the flag on and off.

The layer is a real ``Attention`` registered under its prefix, so the builder
discovers its parameters (sliding window, sinks, scale) the way a model does.
``test_fp8kv_split_prefill_builder_reuse`` runs a sequence of batches through
one builder per flag value, as a serving engine does, so state left in the
builder's persistent buffers by one step would show up in the next.

Where the split applies: fa2 prefill with a model-dtype query, which is every
SM80+ device except SM90 and the SM10x family. There the prefill query is fp8
(and SM10x may prefill on trtllm-gen), so the builder keeps the regular path;
``test_fp8kv_split_prefill_ignored_when_unsupported`` checks that.
"""

import pytest

from vllm.platforms import current_platform

if not current_platform.is_cuda():
    pytest.skip("FlashInfer backend requires a CUDA platform.", allow_module_level=True)

import torch

from tests.v1.attention.test_attention_backends import (
    _clone_kv_cache_in_layout,
    create_and_prepopulate_kv_cache,
)
from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
)
from vllm.config import SpeculativeConfig, set_current_vllm_config
from vllm.model_executor.layers.attention import Attention
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import set_default_torch_dtype, set_random_seed
from vllm.v1.attention.backends.flashinfer import (
    FIPrefill,
    FlashInferBackend,
    FlashInferImpl,
    FlashInferMetadataBuilder,
    Fp8KVSplitPrefillWrapper,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum

# Qwen3.8-27B attention shape: 24 query heads, 4 KV heads, head_dim 256.
NUM_Q_HEADS, NUM_KV_HEADS, HEAD_SIZE = 24, 4, 256
FP8 = torch.float8_e4m3fn
LAYER = "model.layers.0.self_attn.attn"

# SM90 and SM10x prefill with an fp8 query on an fp8 KV cache, so the split is
# off there by design.
FP8_QUERY_PREFILL = current_platform.is_device_capability(
    90
) or current_platform.is_device_capability_family(100)
SPLIT_APPLIES = current_platform.has_device_capability(80) and not FP8_QUERY_PREFILL
# Spec-decode verify rows (q_len 4) run as decodes on XQA (SM12x here).
XQA_DECODE = current_platform.is_device_capability_family(120)

# name -> (decode requests as (context, q_len), prefill requests as (context, new))
SCENARIOS = {
    "fresh": ([], [(0, 700), (0, 333)]),
    "chunked_with_prefix": ([], [(1500, 600)]),
    "page_aligned_prefix": ([], [(1024, 256)]),
    # Context requests are not adjacent: the fresh one between them gets the
    # empty context page, and the trailing fresh one is outside the range.
    "mixed": ([], [(900, 300), (0, 517), (1200, 200), (0, 64)]),
    "fresh_then_context": ([], [(0, 410), (777, 129)]),
    "spec_verify_with_prefills": (
        [(500, 4), (731, 4), (64, 4)],
        [(0, 400), (800, 257)],
    ),
    "spec_verify_with_fresh": ([(300, 4), (1201, 4)], [(0, 129)]),
}


def _references(q, k_full, v_full, ctx_len):
    """Causal float32 attention of q (the new tokens) over k_full/v_full under
    the three KV precisions described in the module docstring."""
    rep = NUM_Q_HEADS // NUM_KV_HEADS
    q_len = q.shape[0]

    def attend(k, v):
        qf = q.float().transpose(0, 1)  # [H, q, D]
        kf = k.float().repeat_interleave(rep, dim=1).transpose(0, 1)
        vf = v.float().repeat_interleave(rep, dim=1).transpose(0, 1)
        s = qf @ kf.transpose(1, 2) * HEAD_SIZE**-0.5
        q_pos = ctx_len + torch.arange(q_len, device=q.device)
        k_pos = torch.arange(k.shape[0], device=q.device)
        s.masked_fill_(k_pos[None, :] > q_pos[:, None], float("-inf"))
        return (s.softmax(-1) @ vf).transpose(0, 1)  # [q, H, D]

    def fp8_round(x):
        return x.to(FP8).to(x.dtype)

    k_split = torch.cat([fp8_round(k_full[:ctx_len]), k_full[ctx_len:]])
    v_split = torch.cat([fp8_round(v_full[:ctx_len]), v_full[ctx_len:]])
    return {
        "bf16": attend(k_full, v_full),
        "split": attend(k_split, v_split),
        "served": attend(fp8_round(k_full), fp8_round(v_full)),
    }


def _rel_err(out, ref):
    return ((out.float() - ref).norm() / ref.norm()).item()


def _make_config(max_model_len, block_size, num_gpu_blocks, cache_dtype):
    vllm_config = create_vllm_config(
        max_model_len=max_model_len,
        dtype=torch.bfloat16,
        block_size=block_size,
        num_gpu_blocks=num_gpu_blocks,
        hf_config_override={
            "num_attention_heads": NUM_Q_HEADS,
            "num_key_value_heads": NUM_KV_HEADS,
            "head_dim": HEAD_SIZE,
        },
    )
    # The override lands in hf_config after the architecture summary is built.
    model_config = vllm_config.model_config
    model_config.model_arch_config = model_config.get_model_arch_config()
    assert model_config.get_head_size() == HEAD_SIZE
    assert model_config.get_total_num_kv_heads() == NUM_KV_HEADS
    vllm_config.cache_config.cache_dtype = cache_dtype
    vllm_config.attention_config.backend = AttentionBackendEnum.FLASHINFER
    layout = FlashInferBackend.supported_kv_cache_layouts()[0]
    vllm_config.cache_config.kv_cache_layout = layout.name
    return vllm_config, layout


def _make_layer(
    vllm_config, device, sliding_window=None, prefix=LAYER, kv_sharing_target=None
):
    """A real Attention layer, registered under ``prefix`` in the config's
    forward context, which is where the metadata builder looks its parameters
    up."""
    with (
        set_current_vllm_config(vllm_config),
        set_default_torch_dtype(torch.bfloat16),
    ):
        layer = Attention(
            num_heads=NUM_Q_HEADS,
            head_size=HEAD_SIZE,
            scale=HEAD_SIZE**-0.5,
            num_kv_heads=NUM_KV_HEADS,
            cache_config=vllm_config.cache_config,
            per_layer_sliding_window=sliding_window,
            prefix=prefix,
            kv_sharing_target_layer_name=kv_sharing_target,
        )
    assert isinstance(layer.impl, FlashInferImpl)
    assert vllm_config.compilation_config.static_forward_context[prefix] is layer
    if kv_sharing_target is not None:
        return layer.to(device), None
    layer_config = layer.get_kv_cache_config(vllm_config)
    assert layer_config is not None
    return layer.to(device), layer_config.spec


def _make_builder(monkeypatch, split: bool, vllm_config, kv_cache_spec, device):
    monkeypatch.setenv("VLLM_FLASHINFER_FP8KV_SPLIT_PREFILL", "1" if split else "0")
    with set_current_vllm_config(vllm_config):
        return FlashInferMetadataBuilder(kv_cache_spec, [LAYER], vllm_config, device)


def _run(builder, vllm_config, layer, cam, q, k, v, kv_cache, layout):
    with set_current_vllm_config(vllm_config):
        metadata = builder.build(common_prefix_len=0, common_attn_metadata=cam)
    # A fresh copy in the physical layout the backend reads.
    kv_cache = _clone_kv_cache_in_layout(kv_cache, layout)
    layer.impl.do_kv_cache_update(layer, k, v, kv_cache, metadata.slot_mapping)
    output = torch.full_like(q, float("nan"))
    layer.impl.forward(layer, q, k, v, kv_cache, metadata, output=output)
    return output, metadata


def _scenario_params():
    for name, (decodes, _) in SCENARIOS.items():
        marks = ()
        if decodes:
            marks = pytest.mark.skipif(
                not XQA_DECODE,
                reason="spec verify rows (q_len 4) run as decodes on XQA, SM12x",
            )
        yield pytest.param(name, marks=marks)


def _scenario_sizes(scenario, block_size):
    decodes, prefills = SCENARIOS[scenario]
    seq_lens = [c + n for c, n in decodes + prefills]
    return max(seq_lens), sum(cdiv(sl, block_size) for sl in seq_lens)


def _make_batch(scenario, block_size, vllm_config, layout, device):
    """q/k/v, a prepopulated fp8 KV cache, the batch metadata and the float32
    references for one scenario."""
    decodes, prefills = SCENARIOS[scenario]
    reqs = decodes + prefills
    seq_lens = [c + n for c, n in reqs]
    query_lens = [n for _, n in reqs]
    batch_spec = BatchSpec(seq_lens=seq_lens, query_lens=query_lens, name=scenario)
    dtype = torch.bfloat16

    # q/k/v as strided views of one fused projection, as a model hands them.
    num_tokens = sum(query_lens)
    k_full, v_full, refs = [], [], []
    q_parts = []
    for ctx, new in reqs:
        k_full.append(torch.randn(ctx + new, NUM_KV_HEADS, HEAD_SIZE, dtype=dtype))
        v_full.append(torch.randn(ctx + new, NUM_KV_HEADS, HEAD_SIZE, dtype=dtype))
        q_parts.append(torch.randn(new, NUM_Q_HEADS, HEAD_SIZE, dtype=dtype))
    k_full = [x.to(device) for x in k_full]
    v_full = [x.to(device) for x in v_full]
    q_parts = [x.to(device) for x in q_parts]
    qkv = torch.empty(
        num_tokens, (NUM_Q_HEADS + 2 * NUM_KV_HEADS) * HEAD_SIZE, dtype=dtype
    ).to(device)
    q, k, v = qkv.split(
        [NUM_Q_HEADS * HEAD_SIZE, NUM_KV_HEADS * HEAD_SIZE, NUM_KV_HEADS * HEAD_SIZE],
        dim=-1,
    )
    q = q.view(num_tokens, NUM_Q_HEADS, HEAD_SIZE)
    k = k.view(num_tokens, NUM_KV_HEADS, HEAD_SIZE)
    v = v.view(num_tokens, NUM_KV_HEADS, HEAD_SIZE)
    q.copy_(torch.cat(q_parts))
    k.copy_(torch.cat([kf[c:] for kf, (c, _) in zip(k_full, reqs)]))
    v.copy_(torch.cat([vf[c:] for vf, (c, _) in zip(v_full, reqs)]))
    for qp, kf, vf, (ctx, _) in zip(q_parts, k_full, v_full, reqs):
        refs.append(_references(qp, kf, vf, ctx))

    cam = create_common_attn_metadata(batch_spec, block_size, device)
    kv_cache = create_and_prepopulate_kv_cache(
        k_contexts=[kf[:c] for kf, (c, _) in zip(k_full, reqs)],
        v_contexts=[vf[:c] for vf, (c, _) in zip(v_full, reqs)],
        block_size=block_size,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=dtype,
        device=device,
        num_blocks=vllm_config.cache_config.num_gpu_blocks,
        common_attn_metadata=cam,
        layout=layout,
        randomize_blocks=True,
        kv_cache_dtype="fp8",
    )
    return cam, q, k, v, kv_cache, refs


def _run_and_check(
    scenario, block_size, vllm_config, layer, layout, builder_off, builder_on, device
):
    """Run one scenario through both builders and check the outputs."""
    decodes, prefills = SCENARIOS[scenario]
    reqs = decodes + prefills
    cam, q, k, v, kv_cache, refs = _make_batch(
        scenario, block_size, vllm_config, layout, device
    )
    run_args = (vllm_config, layer, cam, q, k, v, kv_cache, layout)
    out_off, md_off = _run(builder_off, *run_args)
    out_on, md_on = _run(builder_on, *run_args)

    for b in (builder_off, builder_on):
        assert (b.num_qo_heads, b.num_kv_heads, b.head_dim) == (
            NUM_Q_HEADS,
            NUM_KV_HEADS,
            HEAD_SIZE,
        )
        if decodes:
            assert b.use_xqa, "spec verify rows are meant to run on XQA"
    # The flag selects the split for prefills, and only then.
    assert not builder_off.use_fp8kv_split_prefill
    assert builder_on.use_fp8kv_split_prefill
    assert md_on.num_decodes == len(decodes) == md_off.num_decodes
    assert md_on.num_prefills == len(prefills)
    assert isinstance(md_on.prefill, FIPrefill)
    wrapper = md_on.prefill.wrapper
    assert isinstance(wrapper, Fp8KVSplitPrefillWrapper)
    assert not isinstance(md_off.prefill.wrapper, Fp8KVSplitPrefillWrapper)
    ctx_reqs = [i for i, (c, _) in enumerate(prefills) if c > 0]
    assert wrapper.has_context == bool(ctx_reqs)
    if ctx_reqs:
        starts = [0]
        for _, n in prefills:
            starts.append(starts[-1] + n)
        assert wrapper.ctx_token_start == starts[ctx_reqs[0]]
        assert wrapper.ctx_token_end == starts[ctx_reqs[-1] + 1]

    for name, out in (("off", out_off), ("on", out_on)):
        bad = (~torch.isfinite(out)).any(-1).any(-1).nonzero().flatten()
        assert bad.numel() == 0, (
            name,
            bad.numel(),
            bad[:4].tolist(),
            bad[-4:].tolist(),
        )

    # Decode rows (spec verify) are untouched by the flag.
    num_decode_tokens = sum(n for _, n in decodes)
    assert torch.equal(out_on[:num_decode_tokens], out_off[:num_decode_tokens])
    offset = 0
    for i, ((ctx, new), ref) in enumerate(zip(reqs, refs)):
        rows = slice(offset, offset + new)
        offset += new
        if i < len(decodes):
            assert _rel_err(out_on[rows], ref["served"]) < 2e-2, (scenario, i)
            continue
        err_off_served = _rel_err(out_off[rows], ref["served"])
        err_on_split = _rel_err(out_on[rows], ref["split"])
        err_off_bf16 = _rel_err(out_off[rows], ref["bf16"])
        err_on_bf16 = _rel_err(out_on[rows], ref["bf16"])
        print(
            f"{scenario} block={block_size} req={i} ctx={ctx} new={new}: "
            f"vs all-bf16 regular {err_off_bf16:.2e} split {err_on_bf16:.2e}; "
            f"regular vs its ref {err_off_served:.2e}, split vs its ref "
            f"{err_on_split:.2e}"
        )
        # Each path matches what it is meant to compute, to bf16 accuracy.
        assert err_off_served < 1e-2, (scenario, i, err_off_served)
        assert err_on_split < 1e-2, (scenario, i, err_on_split)
        # The split is closer to the all-bf16 result than the regular path.
        assert err_on_bf16 < err_off_bf16, (scenario, i, err_on_bf16, err_off_bf16)
        if ctx == 0:
            # No fp8 keys at all: bf16 accuracy against the all-bf16 result.
            assert err_on_bf16 < 1e-2, (scenario, i, err_on_bf16)


SPLIT_SKIP = pytest.mark.skipif(
    not SPLIT_APPLIES,
    reason="the split needs fa2 prefill with a model-dtype query: SM80+, "
    "not SM90 or SM10x (fp8 query there)",
)


@SPLIT_SKIP
@pytest.mark.parametrize("block_size", [16, 64])
@pytest.mark.parametrize("scenario", list(_scenario_params()))
def test_fp8kv_split_prefill(dist_init, monkeypatch, scenario, block_size):
    set_random_seed(0)
    device = torch.device("cuda:0")
    max_len, num_blocks = _scenario_sizes(scenario, block_size)
    vllm_config, layout = _make_config(
        max_model_len=max_len,
        block_size=block_size,
        num_gpu_blocks=num_blocks + 8,
        cache_dtype="fp8",
    )
    if SCENARIOS[scenario][0]:
        vllm_config.speculative_config = SpeculativeConfig(
            method="ngram", num_speculative_tokens=3
        )
    layer, kv_cache_spec = _make_layer(vllm_config, device)
    builder_off = _make_builder(monkeypatch, False, vllm_config, kv_cache_spec, device)
    builder_on = _make_builder(monkeypatch, True, vllm_config, kv_cache_spec, device)
    _run_and_check(
        scenario, block_size, vllm_config, layer, layout, builder_off, builder_on, device
    )


# Prefill-only batches in an order that grows and shrinks the context range, so
# a step that reuses page-table entries or context offsets left by the step
# before it would read the wrong pages.
REUSE_SEQUENCE = [
    "mixed",
    "fresh",
    "chunked_with_prefix",
    "fresh_then_context",
    "page_aligned_prefix",
    "mixed",
    "fresh",
    "fresh_then_context",
]


@SPLIT_SKIP
@pytest.mark.parametrize("block_size", [16, 64])
def test_fp8kv_split_prefill_builder_reuse(dist_init, monkeypatch, block_size):
    """One builder per flag value serves every step, as in a serving engine."""
    set_random_seed(0)
    device = torch.device("cuda:0")
    sizes = [_scenario_sizes(name, block_size) for name in REUSE_SEQUENCE]
    vllm_config, layout = _make_config(
        max_model_len=max(m for m, _ in sizes),
        block_size=block_size,
        num_gpu_blocks=max(n for _, n in sizes) + 8,
        cache_dtype="fp8",
    )
    layer, kv_cache_spec = _make_layer(vllm_config, device)
    builder_off = _make_builder(monkeypatch, False, vllm_config, kv_cache_spec, device)
    builder_on = _make_builder(monkeypatch, True, vllm_config, kv_cache_spec, device)
    for scenario in REUSE_SEQUENCE:
        _run_and_check(
            scenario,
            block_size,
            vllm_config,
            layer,
            layout,
            builder_off,
            builder_on,
            device,
        )


@pytest.mark.skipif(
    not current_platform.has_device_capability(80),
    reason="FlashInfer prefill needs SM80+",
)
@pytest.mark.parametrize(
    "case",
    [
        "bf16_kv_cache",
        "sliding_window",
        "batch_invariant",
        "kv_sharing",
        pytest.param(
            "fp8_query",
            marks=pytest.mark.skipif(
                not FP8_QUERY_PREFILL,
                reason="only SM90 and SM10x prefill with an fp8 query",
            ),
        ),
        pytest.param(
            "fa3_on_sm90",
            marks=pytest.mark.skipif(
                not current_platform.is_device_capability(90),
                reason="SM90 only: an unquantized query would run the split on FA3",
            ),
        ),
        pytest.param(
            "trtllm_prefill",
            marks=pytest.mark.skipif(
                not current_platform.is_device_capability_family(100),
                reason="SM10x only: prefill forced onto trtllm-gen",
            ),
        ),
    ],
)
def test_fp8kv_split_prefill_ignored_when_unsupported(dist_init, monkeypatch, case):
    """With the flag set where the split cannot apply, the builder logs a
    warning at startup and keeps the regular path instead of failing (or, for
    KV-sharing layers, failing at the first forward). The layer's sliding window
    and KV-sharing target reach the builder through layer discovery."""
    monkeypatch.setenv("VLLM_FLASHINFER_FP8KV_SPLIT_PREFILL", "1")
    vllm_config, _ = _make_config(
        max_model_len=1024,
        block_size=16,
        num_gpu_blocks=64,
        cache_dtype="auto" if case == "bf16_kv_cache" else "fp8",
    )
    if case in ("fa3_on_sm90", "trtllm_prefill"):
        vllm_config.attention_config.disable_flashinfer_q_quantization = True
    if case == "trtllm_prefill":
        vllm_config.attention_config.use_trtllm_attention = True
    device = torch.device("cuda:0")
    _, kv_cache_spec = _make_layer(
        vllm_config, device, sliding_window=128 if case == "sliding_window" else None
    )
    layer_names = [LAYER]
    if case == "kv_sharing":
        shared = "model.layers.1.self_attn.attn"
        _make_layer(vllm_config, device, prefix=shared, kv_sharing_target=LAYER)
        layer_names.append(shared)
    if case == "batch_invariant":
        monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    with set_current_vllm_config(vllm_config):
        builder = FlashInferMetadataBuilder(
            kv_cache_spec, layer_names, vllm_config, device
        )
    if case == "sliding_window":
        assert builder.window_left == 127
    if case == "fp8_query":
        assert builder.q_data_type_prefill != vllm_config.model_config.dtype
    if case in ("fa3_on_sm90", "trtllm_prefill"):
        assert builder.q_data_type_prefill == vllm_config.model_config.dtype
    assert not builder.use_fp8kv_split_prefill
