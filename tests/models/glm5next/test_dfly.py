# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash DFly2 configuration, context gather and draft attention.

Adapted from vllm-project/vllm#70843.
"""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.models.glm5next.common.dfly_config import (
    GLM53_DFLY_ARCHITECTURE,
    Glm5NextDFlyConfig,
    Glm5NextDFlySpeculatorConfig,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.worker.gpu.spec_decode.speculator_config import get_method_config_class

requires_flashmla = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not (
        current_platform.is_device_capability_family(90)
        or current_platform.is_device_capability_family(100)
    ),
    reason="GLM-5.3 DFly2 on Hopper or Blackwell",
)

# SM100 FlashMLA sparse attention takes only 64 or 128 query heads.
HEADS = 64


def _draft_hf(**overrides) -> SimpleNamespace:
    cfg = dict(
        architectures=[GLM53_DFLY_ARCHITECTURE],
        model_type="glm5_next_text",
        vocab_size=154880,
        hidden_size=4096,
        num_hidden_layers=3,
        num_attention_heads=64,
        kv_lora_rank=512,
        qk_nope_head_dim=256,
        qk_rope_head_dim=0,
        v_head_dim=256,
        mla_use_nope=True,
        mhc=True,
        hc_mult=4,
        hc_eps=1e-6,
        hc_sinkhorn_iters=20,
        rms_norm_eps=1e-5,
        index_topk=2048,
        index_kpool=4,
        dflash_config={
            "block_size": 6,
            "mask_token_id": 154821,
            "causal": True,
            "target_kv_layers": [35, 39, 43],
            "target_index_topk": 2048,
            "mtp_fusion": "slot0",
            "hidden_correction": {
                "intermediate_size": 4096,
                "attentive": {
                    "source_layer": -1,
                    "block_mode": "gated",
                    "block_kv_in": "hidden_embed",
                },
            },
        },
    )
    cfg.update(overrides)
    return SimpleNamespace(**cfg)


def _make_spec(**overrides) -> SimpleNamespace:
    draft_hf = overrides.pop("draft_hf", None) or _draft_hf()
    layer_types = [
        "deepseek_sparse_attention" if i % 4 == 3 else "linear_attention"
        for i in range(45)
    ]
    target_hf = SimpleNamespace(
        model_type="glm5_next_text",
        vocab_size=154880,
        hidden_size=4096,
        num_hidden_layers=45,
        num_attention_heads=64,
        kv_lora_rank=512,
        qk_nope_head_dim=256,
        qk_rope_head_dim=0,
        v_head_dim=256,
        mla_use_nope=True,
        index_topk=2048,
        index_kpool=4,
        layer_types=layer_types,
    )
    parallel = SimpleNamespace(
        tensor_parallel_size=overrides.pop("tp", 4),
        pipeline_parallel_size=overrides.pop("pp", 1),
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
    )
    base = dict(
        custom_method=None,
        method="dfly",
        model="AngelSlim/GLM-5.3-Flash-DFly2-B6",
        num_speculative_tokens=None,
        target_model_config=SimpleNamespace(
            model="zai-org/GLM-5.3-Flash",
            hf_config=target_hf,
            hf_text_config=target_hf,
            dtype=torch.bfloat16,
        ),
        draft_model_config=SimpleNamespace(
            model="AngelSlim/GLM-5.3-Flash-DFly2-B6",
            architectures=list(draft_hf.architectures),
            hf_config=draft_hf,
            hf_text_config=draft_hf,
        ),
        target_parallel_config=parallel,
        draft_tensor_parallel_size=None,
        kv_cache_dtype=None,
        attention_backend=None,
        enable_adaptive_verification=False,
        rejection_sample_method="standard",
    )
    base.update(overrides)
    return SimpleNamespace(**base)


@requires_flashmla
def test_dfly_config_and_speculator_registration():
    cfg = Glm5NextDFlyConfig.from_hf_config(_draft_hf())
    assert cfg.block_size == 6
    assert cfg.mask_token_id == 154821
    assert cfg.target_kv_layers == (35, 39, 43)
    assert cfg.target_index_layers == (35, 39, 43)
    assert cfg.context_local_window == 0
    assert cfg.attentive_source_layer == 2

    spec = _make_spec()
    assert get_method_config_class(spec) is Glm5NextDFlySpeculatorConfig
    Glm5NextDFlySpeculatorConfig.adapt_draft_model_config(spec)
    Glm5NextDFlySpeculatorConfig.resolve_num_speculative_tokens(spec)
    assert spec.num_speculative_tokens == 5
    Glm5NextDFlySpeculatorConfig.apply_options(spec)
    Glm5NextDFlySpeculatorConfig.apply_options(_make_spec(kv_cache_dtype="fp8"))

    # Newer Transformers versions alias `deepseek_sparse_attention` as
    # `indexed_attention`.
    alias_spec = _make_spec()
    alias_spec.target_model_config.hf_text_config.layer_types = [
        "indexed_attention" if i % 4 == 3 else "linear_attention" for i in range(45)
    ]
    Glm5NextDFlySpeculatorConfig.adapt_draft_model_config(alias_spec)


@requires_flashmla
def test_dfly_config_rejects_invalid_settings():
    bad_dflash = _draft_hf()
    bad_dflash.dflash_config = deepcopy(bad_dflash.dflash_config)
    bad_dflash.dflash_config["mtp_fusion"] = "slot1"
    with pytest.raises(ValueError, match="slot0"):
        Glm5NextDFlyConfig.from_hf_config(bad_dflash)

    non_dsa = _draft_hf()
    non_dsa.dflash_config = deepcopy(non_dsa.dflash_config)
    non_dsa.dflash_config["target_kv_layers"] = [34, 39, 43]
    with pytest.raises(ValueError, match="deepseek_sparse_attention"):
        Glm5NextDFlySpeculatorConfig.adapt_draft_model_config(
            _make_spec(draft_hf=non_dsa)
        )

    with pytest.raises(ValueError, match="pipeline_parallel_size=1"):
        Glm5NextDFlySpeculatorConfig.adapt_draft_model_config(_make_spec(pp=2))
    with pytest.raises(ValueError, match="same TP size"):
        Glm5NextDFlySpeculatorConfig.adapt_draft_model_config(
            _make_spec(tp=4, draft_tensor_parallel_size=1)
        )
    with pytest.raises(ValueError, match="MLA KV cache"):
        Glm5NextDFlySpeculatorConfig.apply_options(_make_spec(kv_cache_dtype="int8"))
    with pytest.raises(ValueError, match="MLA KV cache"):
        Glm5NextDFlySpeculatorConfig.apply_options(
            _make_spec(kv_cache_dtype="fp8_ds_mla")
        )
    spec = _make_spec(num_speculative_tokens=6)
    with pytest.raises(ValueError, match=r"num_speculative_tokens in \[1, 5\]"):
        Glm5NextDFlySpeculatorConfig.resolve_num_speculative_tokens(spec)


def _scheduler(max_num_seqs=4, max_num_batched_tokens=64) -> SimpleNamespace:
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
        ),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
    )


@requires_flashmla
@pytest.mark.parametrize("fp8", [True, False])
@pytest.mark.parametrize("window", [0, 3])
@torch.inference_mode()
def test_context_gather_matches_reference(fp8: bool, window: int):
    """Top-k picks before the window, then the window, then the query block;
    rejected picks, null blocks and inactive requests read nothing."""
    from vllm.models.glm5next.nvidia.dfly import DFlyContext
    from vllm.models.glm5next.nvidia.ops.dfly import gather_dfly_context

    torch.manual_seed(3)
    device = torch.device("cuda")
    block_size, num_blocks, history, query_width = 16, 12, 8, 4
    with torch.device(device):
        context = DFlyContext(
            _scheduler(), history=history, window=window, query_width=query_width
        )
        latent = torch.randn(num_blocks, block_size, 512)
        scale = torch.tensor([0.5])
        if fp8:
            cache = (latent / scale).to(torch.float8_e4m3fn).view(torch.uint8)
            values = cache.view(torch.float8_e4m3fn).float() * scale
        else:
            cache = latent.bfloat16()
            values = cache.float()
        # Request 2 has a null block for its second logical block.
        block_table = torch.tensor(
            [[3, 7, 2, 9], [5, 1, 8, 4], [6, -1, 0, 10], [11, 0, 0, 0]],
            dtype=torch.int32,
        )
        snapshot = torch.full((6, history + 2), -1, dtype=torch.int32)
        snapshot[1, :6] = torch.tensor([0, 17, 33, 40, 41, 50], dtype=torch.int32)
        snapshot[4, :5] = torch.tensor([2, 20, 30, 31, 5], dtype=torch.int32)
        snapshot[5, :3] = torch.tensor([0, 1, 2], dtype=torch.int32)
        source_rows = torch.tensor([1, 4, 4, 5], dtype=torch.int64)
        anchors = torch.tensor([42, 32, 35, 3], dtype=torch.int64)
        active = torch.tensor([True, True, True, False])
        context.kv.fill_(7)
        context.indices.fill_(7)

    batch = 4
    gather_dfly_context(
        cache,
        block_table,
        block_size,
        scale,
        snapshot,
        source_rows,
        anchors,
        active,
        context.kv[:batch],
        context.indices[:batch],
        history=history,
        window=window,
        query_width=query_width,
    )

    rows = context.kv.shape[1]
    ctx = history + window
    for b in range(batch):
        anchor = int(anchors[b])
        picks = snapshot[source_rows[b], :history].tolist()
        positions = [p if 0 <= p < anchor - window else -1 for p in picks]
        positions += [anchor - window + i for i in range(window)]
        for col, position in enumerate(positions):
            block = int(block_table[b, position // block_size]) if position >= 0 else -1
            valid = bool(active[b]) and position >= 0 and block >= 0
            expected_index = b * rows + col if valid else -1
            assert int(context.indices[b, col]) == expected_index, (b, col)
            expected = (
                values[block, position % block_size]
                if valid
                else torch.zeros(512, device=device)
            )
            torch.testing.assert_close(
                context.kv[b, col].float(), expected, atol=0, rtol=0
            )
        tail = context.indices[b, ctx:].tolist()
        expected_tail = [
            b * rows + ctx + i if active[b] and i < query_width else -1
            for i in range(len(tail))
        ]
        assert tail == expected_tail, b


def _norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.float()
    return (
        x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight.float()
    ).bfloat16()


def _model_config() -> SimpleNamespace:
    return SimpleNamespace(
        hidden_size=128,
        num_attention_heads=HEADS,
        qk_nope_head_dim=32,
        qk_rope_head_dim=0,
        v_head_dim=32,
        kv_lora_rank=512,
        q_lora_rank=64,
        rms_norm_eps=1e-5,
    )


def _init(module: torch.nn.Module) -> None:
    for name, param in module.named_parameters():
        if name.endswith("norm.weight"):
            param.uniform_(0.5, 1.5)
        else:
            param.normal_(0, 0.05)


def _mla_read(q, latent, kv_b, scale):
    """Unabsorbed MLA: per-head keys and values from latent rows."""
    heads, dim = q.shape[0], q.shape[1]
    w_uk, w_uv = kv_b[:, :dim].float(), kv_b[:, dim:].float()
    if latent.shape[0] == 0:
        return torch.zeros(heads, w_uv.shape[1], device=q.device)
    keys = torch.einsum("hpl,kl->hkp", w_uk, latent.float())
    values = torch.einsum("hvl,kl->hkv", w_uv, latent.float())
    scores = torch.einsum("hp,hkp->hk", q.float(), keys) * scale
    return torch.einsum("hk,hkv->hv", torch.softmax(scores, -1), values)


@requires_flashmla
@torch.inference_mode()
def test_backbone_attention_matches_causal_mla_reference(dist_init):
    """Each query reads its context and the block slots up to itself, with
    the absorbed latent attention equal to unabsorbed MLA."""
    from vllm.models.glm5next.nvidia.dfly import DFlyAttention, DFlyContext

    config = _model_config()
    torch.manual_seed(5)
    batch, width, history = 3, 4, 8
    with (
        set_current_vllm_config(VllmConfig()),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda"),
    ):
        context = DFlyContext(
            _scheduler(), history=history, window=0, query_width=width
        )
        attn = DFlyAttention(config, context, "attn")
        _init(attn)
        context.kv.normal_()
        context.indices.fill_(-1)
        rows = context.kv.shape[1]
        picks = {0: [0, 3, 5], 1: [], 2: list(range(history))}
        for b, cols in picks.items():
            for col in cols:
                context.indices[b, col] = b * rows + col
            context.indices[b, history : history + width] = (
                b * rows + history + torch.arange(width)
            )
        hidden = torch.randn(batch * width, config.hidden_size)
        actual = attn(hidden)

    eps = config.rms_norm_eps
    kv = _norm(
        F.linear(hidden, attn.kv_a_proj_with_mqa.weight),
        attn.kv_a_layernorm.weight,
        eps,
    )
    q = _norm(F.linear(hidden, attn.q_a_proj.weight), attn.q_a_layernorm.weight, eps)
    q = F.linear(q, attn.q_b_proj.weight).view(-1, HEADS, config.qk_nope_head_dim)
    kv_b = attn.kv_b_proj.weight.view(HEADS, -1, 512)
    reads = []
    for b in range(batch):
        for i in range(width):
            latent = torch.cat(
                (
                    context.kv[b, picks[b]],
                    kv.view(batch, width, -1)[b, : i + 1],
                )
            )
            reads.append(
                _mla_read(q[b * width + i], latent, kv_b, config.qk_nope_head_dim**-0.5)
            )
    expected = F.linear(torch.stack(reads).flatten(1).bfloat16(), attn.o_proj.weight)
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)


@requires_flashmla
@torch.inference_mode()
def test_attentive_correction_matches_upstream_reference(dist_init):
    """Each slot's correction reads the target context (no sink) and the gated
    block prefix (own sink, relative bias), as upstream's correction does."""
    from vllm.models.glm5next.nvidia.dfly import DFlyContext, DFlyHiddenCorrection

    config = _model_config()
    dfly = SimpleNamespace(hidden_correction_intermediate_size=96)
    torch.manual_seed(11)
    batch, width, history = 2, 6, 8
    with (
        set_current_vllm_config(VllmConfig()),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda"),
    ):
        correction = DFlyHiddenCorrection(config, dfly, "correction")
        context = DFlyContext(
            _scheduler(), history=history, window=0, query_width=width
        )
        attn = correction.attention
        attn.context = context
        _init(correction)
        context.kv.normal_()
        context.indices.fill_(-1)
        rows = context.kv.shape[1]
        # Request 1 has no target context; its block correction still applies.
        picks = {0: [0, 2, 7], 1: []}
        for b, cols in picks.items():
            for col in cols:
                context.indices[b, col] = b * rows + col
            # Query rows must not leak into the context-only read.
            context.indices[b, history : history + width] = (
                b * rows + history + torch.arange(width)
            )
        hidden = torch.randn(batch, width, config.hidden_size)
        embeddings = torch.randn_like(hidden)
        block_keys = torch.zeros(batch, width, 512)
        correction.write_slot0_block_key(hidden[:, 0], embeddings[:, 0], block_keys)

    eps = config.rms_norm_eps
    scale = config.qk_nope_head_dim**-0.5
    kv_b = attn.kv_b_proj.weight.view(HEADS, -1, 512)
    w_uk = kv_b[:, : config.qk_nope_head_dim].float()
    w_uv = kv_b[:, config.qk_nope_head_dim :].float()

    def combine(h, e):
        return torch.cat(
            (
                _norm(h, correction.hidden_norm.weight, eps),
                _norm(e, correction.embed_norm.weight, eps),
            ),
            -1,
        )

    expected_keys = [
        _norm(
            F.linear(combine(hidden[:, 0], embeddings[:, 0]), attn.kv_in.weight),
            attn.kv_a_layernorm.weight,
            eps,
        )
    ]
    torch.testing.assert_close(block_keys[:, 0], expected_keys[0], atol=0.03, rtol=0.03)
    for slot in range(1, width):
        h, e = hidden[:, slot], embeddings[:, slot]
        actual = correction(h, e, block_keys, slot)
        inputs = combine(h, e)
        expected_keys.append(
            _norm(F.linear(inputs, attn.kv_in.weight), attn.kv_a_layernorm.weight, eps)
        )
        torch.testing.assert_close(
            block_keys[:, slot], expected_keys[-1], atol=0.016, rtol=0.016
        )
        q = _norm(F.linear(inputs, attn.q_in.weight), attn.q_a_layernorm.weight, eps)
        q = F.linear(q, attn.q_b_proj.weight).view(batch, HEADS, -1)
        ctx = torch.stack(
            [
                _mla_read(q[b], context.kv[b, picks[b]], kv_b, scale)
                for b in range(batch)
            ]
        )
        q_latent = torch.einsum("bhp,hpl->bhl", q.float(), w_uk)
        keys = torch.stack(expected_keys, 1).float()
        logits = torch.einsum("bhl,bkl->bhk", q_latent, keys) * scale
        logits += attn.block_rel_bias.float()[:, torch.arange(slot, -1, -1)]
        sink = attn.block_sink.float()[None, :, None].expand(batch, -1, -1)
        probs = torch.softmax(torch.cat((logits, sink), -1), -1)[..., :-1]
        read = torch.einsum("bhk,bkl->bhl", probs, keys)
        gate = torch.tanh(
            F.linear(inputs, attn.block_gate.weight).float()
            + attn.block_gate_bias.float()[:, slot]
        )
        block = torch.einsum("bhl,hvl->bhv", read * gate[..., None], w_uv)
        attentive = F.linear((ctx + block).flatten(1).bfloat16(), attn.o_proj.weight)
        g, u = F.linear(inputs, correction.gate_up_proj.weight).chunk(2, -1)
        delta = F.linear(
            (F.silu(g.float()) * u.float()).bfloat16(), correction.down_proj.weight
        )
        expected = h + delta + attentive
        torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.03)
