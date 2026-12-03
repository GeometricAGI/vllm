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

Decode rows (spec-decode verify steps, q_len = 4, on XQA) must be bit-identical
with the flag on and off.
"""

import pytest

from vllm.platforms import current_platform

if not current_platform.is_cuda():
    pytest.skip("FlashInfer backend requires a CUDA platform.", allow_module_level=True)

import unittest.mock

import torch

from tests.v1.attention.test_attention_backends import (
    MockAttentionLayer,
    _clone_kv_cache_in_layout,
    create_and_prepopulate_kv_cache,
)
from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_standard_kv_cache_spec,
    create_vllm_config,
)
from vllm.config import SpeculativeConfig, set_current_vllm_config
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backends.flashinfer import (
    FIPrefill,
    FlashInferBackend,
    FlashInferImpl,
    FlashInferMetadataBuilder,
    Fp8KVSplitPrefillWrapper,
)
from vllm.v1.attention.backends.utils import PerLayerParameters

# Qwen3.8-27B attention shape: 24 query heads, 4 KV heads, head_dim 256.
NUM_Q_HEADS, NUM_KV_HEADS, HEAD_SIZE = 24, 4, 256
FP8 = torch.float8_e4m3fn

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


def _run(
    monkeypatch, split: bool, vllm_config, kv_cache_spec, cam, q, k, v, kv_cache, layout
):
    monkeypatch.setenv("VLLM_FLASHINFER_FP8KV_SPLIT_PREFILL", "1" if split else "0")
    device = q.device
    params = {
        "layer.0": PerLayerParameters(
            window_left=-1,
            logits_soft_cap=None,
            sm_scale=HEAD_SIZE**-0.5,
            has_sinks=False,
        )
    }
    with (
        unittest.mock.patch(
            "vllm.v1.attention.backends.flashinfer.get_per_layer_parameters",
            lambda *args, **kwargs: params,
        ),
        set_current_vllm_config(vllm_config),
    ):
        builder = FlashInferMetadataBuilder(
            kv_cache_spec, ["layer.0"], vllm_config, device
        )
        metadata = builder.build(common_prefix_len=0, common_attn_metadata=cam)
        impl = FlashInferImpl(
            num_heads=NUM_Q_HEADS,
            head_size=HEAD_SIZE,
            scale=HEAD_SIZE**-0.5,
            num_kv_heads=NUM_KV_HEADS,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="fp8",
        )
    layer = MockAttentionLayer(device)
    # A fresh copy in the physical layout the backend reads.
    kv_cache = _clone_kv_cache_in_layout(kv_cache, layout)
    impl.do_kv_cache_update(layer, k, v, kv_cache, metadata.slot_mapping)
    output = torch.full_like(q, float("nan"))
    impl.forward(layer, q, k, v, kv_cache, metadata, output=output)
    return output, builder, metadata


@pytest.mark.skipif(
    not current_platform.has_device_capability(80),
    reason="FlashInfer fa2 prefill needs SM80+",
)
@pytest.mark.parametrize("block_size", [16, 64])
@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_fp8kv_split_prefill(monkeypatch, scenario, block_size):
    set_random_seed(0)
    decodes, prefills = SCENARIOS[scenario]
    reqs = decodes + prefills
    seq_lens = [c + n for c, n in reqs]
    query_lens = [n for _, n in reqs]
    batch_spec = BatchSpec(seq_lens=seq_lens, query_lens=query_lens, name=scenario)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16

    vllm_config = create_vllm_config(
        max_model_len=max(seq_lens),
        dtype=dtype,
        block_size=block_size,
        num_gpu_blocks=sum(cdiv(s, block_size) for s in seq_lens) + 8,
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
    if decodes:
        vllm_config.speculative_config = SpeculativeConfig(
            method="ngram", num_speculative_tokens=3
        )
    vllm_config.cache_config.cache_dtype = "fp8"
    layout = FlashInferBackend.supported_kv_cache_layouts()[0]
    vllm_config.cache_config.kv_cache_layout = layout.name
    kv_cache_spec = create_standard_kv_cache_spec(vllm_config)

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

    out_off, builder_off, md_off = _run(
        monkeypatch, False, vllm_config, kv_cache_spec, cam, q, k, v, kv_cache, layout
    )
    out_on, builder_on, md_on = _run(
        monkeypatch, True, vllm_config, kv_cache_spec, cam, q, k, v, kv_cache, layout
    )

    for b in (builder_off, builder_on):
        assert (b.num_qo_heads, b.num_kv_heads, b.head_dim) == (
            NUM_Q_HEADS,
            NUM_KV_HEADS,
            HEAD_SIZE,
        )
        assert b.use_xqa, "decode rows are meant to run on XQA"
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

    # Decode rows (spec verify on XQA) are untouched by the flag.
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


@pytest.mark.skipif(
    not current_platform.has_device_capability(80),
    reason="FlashInfer fa2 prefill needs SM80+",
)
@pytest.mark.parametrize("case", ["bf16_kv_cache", "sliding_window"])
def test_fp8kv_split_prefill_ignored_when_unsupported(monkeypatch, case):
    """With the flag set where the split cannot apply, the builder logs a
    warning and keeps the regular path instead of failing."""
    monkeypatch.setenv("VLLM_FLASHINFER_FP8KV_SPLIT_PREFILL", "1")
    vllm_config = create_vllm_config(
        max_model_len=1024,
        dtype=torch.bfloat16,
        block_size=16,
        num_gpu_blocks=64,
        hf_config_override={
            "num_attention_heads": NUM_Q_HEADS,
            "num_key_value_heads": NUM_KV_HEADS,
            "head_dim": HEAD_SIZE,
        },
    )
    model_config = vllm_config.model_config
    model_config.model_arch_config = model_config.get_model_arch_config()
    vllm_config.cache_config.cache_dtype = "auto" if case == "bf16_kv_cache" else "fp8"
    layout = FlashInferBackend.supported_kv_cache_layouts()[0]
    vllm_config.cache_config.kv_cache_layout = layout.name
    kv_cache_spec = create_standard_kv_cache_spec(vllm_config)
    params = {
        "layer.0": PerLayerParameters(
            window_left=127 if case == "sliding_window" else -1,
            logits_soft_cap=None,
            sm_scale=HEAD_SIZE**-0.5,
            has_sinks=False,
        )
    }
    with (
        unittest.mock.patch(
            "vllm.v1.attention.backends.flashinfer.get_per_layer_parameters",
            lambda *args, **kwargs: params,
        ),
        set_current_vllm_config(vllm_config),
    ):
        builder = FlashInferMetadataBuilder(
            kv_cache_spec, ["layer.0"], vllm_config, torch.device("cuda:0")
        )
    assert not builder.use_fp8kv_split_prefill
