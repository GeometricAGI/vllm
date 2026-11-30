# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash DFly2 draft model (`DFlyGlm53DraftModel`).

Ported from vllm-project/vllm#70843 onto the model-neutral DFly speculator.
- Slot-0 MTP fusion injects the target's final hidden state into the anchor.
- Delayed-mHC decoder layers run NoPE MLA over the paired target layers' KV
  and top-k picks, then a causal query block, and MoE FFNs.
- Per-slot hidden-state correction adds a SwiGLU update and gated attentive
  correction over the source layer's context and the drafted block prefix.

Where upstream runs vLLM's sparse MLA backend over the target's paged cache and
writes the query block's KV into the target's lookahead slots, this port
gathers each request's context into a request-local BF16 buffer, as the
DeepSeek-V4.1 DFly2 port does, and runs FlashMLA's sparse kernel over it. The
draft owns no KV cache and builds no attention metadata, so the query step is
one FULL CUDA graph.
"""

from collections.abc import Iterable
from copy import deepcopy
from typing import Any

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.fused_moe import fused_moe_make_expert_params_mapping
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mhc import MHCPostOp, MHCPreDelayedOp, hc_expand
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    sharded_weight_loader,
)
from vllm.models.glm5next.common.dfly_config import (
    MAX_BLOCK_SLOTS,
    Glm5NextDFlyConfig,
    Glm5NextDFlySpeculatorConfig,
)
from vllm.models.glm5next.common.model import (
    _MHC_POST_MULT_VALUE,
    Glm5NextMLP,
    Glm5NextMoE,
)
from vllm.utils.math_utils import round_up
from vllm.v1.attention.ops.flashmla import flash_mla_sparse_fwd

from .ops.dfly import INDEX_ALIGNMENT, LATENT_DIM


class DFlyContext(nn.Module):
    """Request-local latent KV and sparse indices of one draft layer: the
    gathered target context, then the query block."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        history: int,
        window: int,
        query_width: int,
    ) -> None:
        super().__init__()
        self.history = history
        self.window = window
        self.query_width = query_width
        self.context_width = history + window
        rows = self.context_width + query_width
        width = round_up(rows, INDEX_ALIGNMENT)
        scheduler = vllm_config.scheduler_config
        batch = min(
            scheduler.max_num_seqs, scheduler.max_num_batched_tokens // query_width
        )
        self.register_buffer(
            "kv",
            torch.zeros(batch, rows, LATENT_DIM, dtype=vllm_config.model_config.dtype),
            persistent=False,
        )
        self.register_buffer(
            "indices",
            torch.full((batch, width), -1, dtype=torch.int32),
            persistent=False,
        )
        column = torch.arange(width)
        slot = column - self.context_width
        # Query `i` of the block reads the context and block slots `0..i`.
        self.register_buffer(
            "block_mask",
            (slot < 0) | (slot <= torch.arange(query_width)[:, None]),
            persistent=False,
        )
        self.register_buffer("context_mask", slot < 0, persistent=False)

    def attend(self, q: torch.Tensor, scale: float, *, block: bool) -> torch.Tensor:
        """Latent attention of `q` ([tokens, heads, 512]): the query block's
        tokens over the context and the causal block, or one token per request
        over the context only. Queries with nothing to read get zeros."""
        width = self.query_width if block else 1
        tokens, heads, dim = q.shape
        batch = tokens // width
        # FlashMLA's SM100 sparse kernel takes 64 or 128 query heads.
        padded_heads = 64 if heads <= 64 else 128
        if heads != padded_heads:
            q = torch.nn.functional.pad(q, (0, 0, 0, padded_heads - heads))
        keys = self.indices[:batch]
        if block:
            indices = torch.where(self.block_mask, keys[:, None, :], -1)
        else:
            indices = torch.where(self.context_mask, keys, -1)[:, None, :]
        indices = indices.reshape(tokens, 1, -1)
        result = flash_mla_sparse_fwd(
            q=q.contiguous(),
            kv=self.kv[:batch].view(-1, 1, dim),
            indices=indices,
            sm_scale=scale,
            d_v=dim,
        )
        # The fork's FlashMLA returns [out, max_logits, lse].
        out = result[0] if isinstance(result, (tuple, list)) else result
        alive = (indices >= 0).any(-1).unsqueeze(-1)
        return torch.where(alive, out[:, :heads], 0)


class DFlyLatentMLA(nn.Module):
    """The absorbed NoPE MLA projections shared by the backbone attention and
    the attentive correction."""

    def __init__(self, config: Any, prefix: str) -> None:
        super().__init__()
        tp = get_tensor_model_parallel_world_size()
        assert config.num_attention_heads % tp == 0
        assert config.qk_rope_head_dim == 0, "GLM-5.3 DFly attention is NoPE"
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_local_heads = config.num_attention_heads // tp
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.v_head_dim = config.v_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.scaling = self.qk_nope_head_dim**-0.5
        self.q_a_layernorm = RMSNorm(config.q_lora_rank, eps=config.rms_norm_eps)
        self.kv_a_layernorm = RMSNorm(config.kv_lora_rank, eps=config.rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            config.q_lora_rank,
            self.num_heads * self.qk_nope_head_dim,
            bias=False,
            return_bias=False,
            prefix=f"{prefix}.q_b_proj",
        )
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            return_bias=False,
            prefix=f"{prefix}.kv_b_proj",
        )
        self.o_proj = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            self.hidden_size,
            bias=False,
            return_bias=False,
            prefix=f"{prefix}.o_proj",
        )

    def _kv_b(self) -> torch.Tensor:
        return self.kv_b_proj.weight.view(
            self.num_local_heads,
            self.qk_nope_head_dim + self.v_head_dim,
            self.kv_lora_rank,
        )

    def query(self, q_c: torch.Tensor) -> torch.Tensor:
        """`[tokens, heads, kv_lora_rank]` latent queries from the q-LoRA input."""
        q = self.q_b_proj(self.q_a_layernorm(q_c)).view(
            -1, self.num_local_heads, self.qk_nope_head_dim
        )
        w_uk = self._kv_b()[:, : self.qk_nope_head_dim]
        return torch.bmm(q.transpose(0, 1), w_uk).transpose(0, 1)

    def output(self, latent: torch.Tensor) -> torch.Tensor:
        """The output projection of `[tokens, heads, kv_lora_rank]` reads."""
        w_uv = self._kv_b()[:, self.qk_nope_head_dim :].transpose(1, 2)
        values = torch.bmm(latent.transpose(0, 1).to(w_uv.dtype), w_uv)
        return self.o_proj(values.transpose(0, 1).reshape(latent.shape[0], -1))


class DFlyAttention(DFlyLatentMLA):
    """Backbone attention: the query block over the target context and the
    causal block prefix."""

    def __init__(self, config: Any, context: DFlyContext, prefix: str) -> None:
        super().__init__(config, prefix)
        self.q_a_proj = ReplicatedLinear(
            config.hidden_size,
            config.q_lora_rank,
            bias=False,
            return_bias=False,
            prefix=f"{prefix}.q_a_proj",
        )
        self.kv_a_proj_with_mqa = ReplicatedLinear(
            config.hidden_size,
            config.kv_lora_rank,
            bias=False,
            return_bias=False,
            prefix=f"{prefix}.kv_a_proj_with_mqa",
        )
        self.context = context

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        context = self.context
        batch = hidden_states.shape[0] // context.query_width
        kv = self.kv_a_layernorm(self.kv_a_proj_with_mqa(hidden_states))
        context.kv[:batch, context.context_width :].copy_(
            kv.view(batch, context.query_width, -1)
        )
        q = self.query(self.q_a_proj(hidden_states))
        return self.output(context.attend(q, self.scaling, block=True))


class DFlyAttentiveCorrection(DFlyLatentMLA):
    """One block slot's NoPE context attention plus gated attention over the
    block prefix."""

    def __init__(self, config: Any, prefix: str) -> None:
        super().__init__(config, prefix)
        self.q_in = ReplicatedLinear(
            2 * self.hidden_size,
            config.q_lora_rank,
            bias=False,
            return_bias=False,
            prefix=f"{prefix}.q_in",
        )
        # Block-prefix keys (block_mode='gated', block_kv_in='hidden_embed').
        self.kv_in = ReplicatedLinear(
            2 * self.hidden_size,
            self.kv_lora_rank,
            bias=False,
            return_bias=False,
            prefix=f"{prefix}.kv_in",
        )
        self.block_gate = ColumnParallelLinear(
            2 * self.hidden_size,
            self.num_heads,
            bias=False,
            return_bias=False,
            prefix=f"{prefix}.block_gate",
        )
        for name, shape in (
            ("block_sink", (self.num_local_heads,)),
            ("block_rel_bias", (self.num_local_heads, MAX_BLOCK_SLOTS)),
            ("block_gate_bias", (self.num_local_heads, MAX_BLOCK_SLOTS)),
        ):
            param = nn.Parameter(torch.zeros(shape), requires_grad=False)
            param.weight_loader = sharded_weight_loader(0)  # type: ignore[attr-defined]
            self.register_parameter(name, param)
        self.register_buffer(
            "slot_offsets",
            torch.arange(MAX_BLOCK_SLOTS, dtype=torch.long),
            persistent=False,
        )
        # The source layer's context, bound by the model.
        self.context: DFlyContext | None = None

    def block_key(self, inputs: torch.Tensor) -> torch.Tensor:
        """`[batch, kv_lora_rank]` block key of normalized `[h; e]` inputs."""
        return self.kv_a_layernorm(self.kv_in(inputs))

    def forward(
        self, inputs: torch.Tensor, block_keys: torch.Tensor, slot: int
    ) -> torch.Tensor:
        assert self.context is not None
        block_keys[:, slot].copy_(self.block_key(inputs))
        q = self.query(self.q_in(inputs))
        context = self.context.attend(q, self.scaling, block=False)

        # Gated causal attention over block slots 0..slot, with its own sink.
        q = q.float()
        keys = block_keys[:, : slot + 1].float()
        logits = torch.einsum("bhl,bkl->bhk", q, keys) * self.scaling
        # Distance back from `slot`: [slot, slot - 1, ..., 0].
        back = slot - self.slot_offsets[: slot + 1]
        logits = logits + self.block_rel_bias.float()[:, back].unsqueeze(0)
        total = torch.logaddexp(
            torch.logsumexp(logits, dim=-1, keepdim=True),
            self.block_sink.float().view(1, -1, 1),
        )
        read = torch.einsum("bhk,bkl->bhl", torch.exp(logits - total), keys)
        gate = torch.tanh(
            self.block_gate(inputs).float()
            + self.block_gate_bias.float()[:, slot].unsqueeze(0)
        )
        return self.output(context.float() + read * gate.unsqueeze(-1))


class DFlyHiddenCorrection(nn.Module):
    """Per-slot SwiGLU and attentive hidden-state correction."""

    def __init__(
        self, config: Any, dfly_config: Glm5NextDFlyConfig, prefix: str
    ) -> None:
        super().__init__()
        d = config.hidden_size
        intermediate = dfly_config.hidden_correction_intermediate_size
        self.hidden_norm = RMSNorm(d, eps=config.rms_norm_eps)
        self.embed_norm = RMSNorm(d, eps=config.rms_norm_eps)
        self.gate_up_proj = MergedColumnParallelLinear(
            2 * d,
            [intermediate, intermediate],
            bias=False,
            return_bias=False,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.act = SiluAndMul()
        self.down_proj = RowParallelLinear(
            intermediate,
            d,
            bias=False,
            return_bias=False,
            prefix=f"{prefix}.down_proj",
        )
        self.attention = DFlyAttentiveCorrection(config, f"{prefix}.attention")

    def combine(self, hidden: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            (self.hidden_norm(hidden), self.embed_norm(embedding.to(hidden.dtype))),
            dim=-1,
        )

    def write_slot0_block_key(
        self, hidden: torch.Tensor, anchor_embed: torch.Tensor, block_keys: torch.Tensor
    ) -> None:
        """Slot 0's block key, from `[norm(h_0); norm(E(anchor))]`."""
        block_keys[:, 0].copy_(
            self.attention.block_key(self.combine(hidden, anchor_embed))
        )

    def forward(
        self,
        hidden: torch.Tensor,
        embedding: torch.Tensor,
        block_keys: torch.Tensor,
        slot: int,
    ) -> torch.Tensor:
        inputs = self.combine(hidden, embedding)
        delta = self.down_proj(self.act(self.gate_up_proj(inputs)))
        return hidden + delta + self.attention(inputs, block_keys, slot)


class DFlyFusion(nn.Module):
    """Slot-0 MTP fusion: `anchor + gate * eh_proj([enorm(anchor); hnorm(h)])`."""

    def __init__(self, hidden_size: int, rms_norm_eps: float, prefix: str) -> None:
        super().__init__()
        self.enorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.hnorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.eh_proj = ReplicatedLinear(
            2 * hidden_size,
            hidden_size,
            bias=False,
            return_bias=False,
            prefix=f"{prefix}.eh_proj",
        )
        self.gate = nn.Parameter(torch.zeros(hidden_size), requires_grad=False)

    def forward(self, anchor: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        fused = self.eh_proj(
            torch.cat((self.enorm(anchor), self.hnorm(hidden.to(anchor.dtype))), -1)
        )
        return anchor + self.gate.to(fused.dtype) * fused


class DFlyDecoderLayer(nn.Module):
    """Delayed-mHC decoder layer matching AngelSpec's `DFlashDecoderLayer`."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: Any,
        layer_idx: int,
        context: DFlyContext,
        prefix: str,
    ) -> None:
        super().__init__()
        self.rms_norm_eps = config.rms_norm_eps
        self.hc_eps = config.hc_eps
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.self_attn = DFlyAttention(config, context, f"{prefix}.self_attn")

        mlp_layer_types = getattr(config, "mlp_layer_types", None) or []
        mlp_type = (
            mlp_layer_types[layer_idx] if layer_idx < len(mlp_layer_types) else "sparse"
        )
        if getattr(config, "n_routed_experts", None) and mlp_type == "sparse":
            # Keep the shared expert separate: a draft checkpoint may leave it
            # unclamped while the routed experts clamp.
            self.mlp: nn.Module = Glm5NextMoE(
                config=config,
                parallel_config=vllm_config.parallel_config,
                quant_config=None,
                prefix=f"{prefix}.mlp",
                allow_fused_shared_experts=False,
            )
            if (
                not getattr(config, "shared_expert_swiglu_clamp", True)
                and self.mlp.shared_experts is not None
            ):
                self.mlp.shared_experts.swiglu_limit = None
                self.mlp.shared_experts.act_fn = SiluAndMul()
        else:
            self.mlp = Glm5NextMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                prefix=f"{prefix}.mlp",
                swiglu_limit=getattr(config, "swiglu_limit", None),
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        mix = (2 + config.hc_mult) * config.hc_mult
        width = config.hc_mult * config.hidden_size
        self.hc_attn_fn = nn.Parameter(torch.empty(mix, width, dtype=torch.float32))
        self.hc_attn_base = nn.Parameter(torch.empty(mix, dtype=torch.float32))
        self.hc_attn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))
        self.hc_ffn_fn = nn.Parameter(torch.empty(mix, width, dtype=torch.float32))
        self.hc_ffn_base = nn.Parameter(torch.empty(mix, dtype=torch.float32))
        self.hc_ffn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))
        self.mhc_pre_delayed_op = MHCPreDelayedOp()
        self.mhc_post_op = MHCPostOp()

    def _pre(self, residual, fn, scale, base, norm, pre_mix, **post):
        return self.mhc_pre_delayed_op(
            residual=residual,
            fn=fn,
            hc_scale=scale,
            hc_base=base,
            rms_eps=self.rms_norm_eps,
            hc_pre_eps=self.hc_eps,
            hc_sinkhorn_eps=self.hc_eps,
            hc_post_mult_value=_MHC_POST_MULT_VALUE,
            sinkhorn_repeat=self.hc_sinkhorn_iters,
            pre_mix=pre_mix,
            norm_weight=norm.weight.data,
            norm_eps=norm.variance_epsilon,
            **post,
        )

    def forward(
        self, residual: torch.Tensor, pre_mix: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One delayed-mHC layer; returns `(residual, next_pre_mix)`."""
        residual, attn_post, attn_comb, attn_in, attn_pre = self._pre(
            residual,
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            self.input_layernorm,
            pre_mix,
        )
        attn_out = self.self_attn(attn_in)
        residual, ffn_post, ffn_comb, ffn_in, ffn_pre = self._pre(
            residual,
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            self.post_attention_layernorm,
            attn_pre,
            sublayer_out=attn_out,
            post_layer_mix=attn_post,
            comb_res_mix=attn_comb,
        )
        residual = self.mhc_post_op(self.mlp(ffn_in), residual, ffn_post, ffn_comb)
        return residual, ffn_pre


class Glm5NextDFlyModel(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        spec = vllm_config.speculative_config
        assert spec is not None and spec.num_speculative_tokens is not None
        config = deepcopy(vllm_config.model_config.hf_text_config)
        dfly_config = Glm5NextDFlyConfig.from_hf_config(config)
        # The speculator fills the block's draft slots with this token.
        config.mask_token_id = dfly_config.mask_token_id
        self.config = config
        self.dfly_config = dfly_config
        self.hc_mult = config.hc_mult
        self.query_width = spec.num_speculative_tokens + 1

        target = (
            spec.target_model_config.hf_text_config
            if spec.target_model_config is not None
            else config
        )
        # The kpool indexer keeps the incomplete trailing pool beyond top-k.
        history = dfly_config.target_index_topk + (target.index_kpool or 1) - 1
        self.embed_tokens: nn.Module | None = None
        self.layers = nn.ModuleList(
            [
                DFlyDecoderLayer(
                    vllm_config,
                    config,
                    i,
                    DFlyContext(
                        vllm_config,
                        history=history,
                        window=dfly_config.context_local_window,
                        query_width=self.query_width,
                    ),
                    prefix=f"{prefix}.layers.{i}",
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.final_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mtp_fusion = DFlyFusion(
            config.hidden_size, config.rms_norm_eps, f"{prefix}.mtp_fusion"
        )
        self.hidden_correction = DFlyHiddenCorrection(
            config, dfly_config, f"{prefix}.hidden_correction"
        )
        # The correction reads the source layer's context, which pairs the
        # same target KV and index layers.
        source = self.layers[dfly_config.attentive_source_layer]
        self.hidden_correction.attention.context = source.self_attn.context

    def contexts(self) -> list[DFlyContext]:
        return [layer.self_attn.context for layer in self.layers]

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        residual = hc_expand(inputs_embeds, self.hc_mult)
        pre_mix: torch.Tensor | None = None
        for layer in self.layers:
            residual, pre_mix = layer(residual, pre_mix)
        assert pre_mix is not None
        collapsed = (
            (pre_mix.unsqueeze(-1) * residual.float()).sum(dim=1).to(residual.dtype)
        )
        return self.final_norm(collapsed)


class Glm5NextDFlyForCausalLM(nn.Module):
    speculator_config_class = Glm5NextDFlySpeculatorConfig
    has_own_embed_tokens = False
    has_own_lm_head = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.model = Glm5NextDFlyModel(
            vllm_config, f"{prefix}.model" if prefix else "model"
        )
        self.config = self.model.config
        self.dfly_config = self.model.dfly_config
        self.lm_head: nn.Module | None = None
        self.logits_processor = LogitsProcessor(self.config.vocab_size)
        self.logits_processor.use_all_gather = True

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        assert self.model.embed_tokens is not None, "DFly embedding is not bound"
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        return self.model(inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        assert self.lm_head is not None, "DFly requires the target LM head"
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]
        expert_params_mapping = fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts,
        )
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            if name.startswith(("confidence_head.", "model.confidence_head.")):
                continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name or "mlp.experts." in name:
                    continue
                name_mapped = name.replace(weight_name, param_name)
                param = params_dict[name_mapped]
                param.weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(name_mapped)
                break
            else:
                if "mlp.experts." in name:
                    for (
                        param_name,
                        weight_name,
                        expert_id,
                        expert_shard_id,
                    ) in expert_params_mapping:
                        if weight_name not in name:
                            continue
                        name_mapped = name.replace(weight_name, param_name)
                        param = params_dict[name_mapped]
                        param.weight_loader(
                            param,
                            loaded_weight,
                            name_mapped,
                            expert_id=expert_id,
                            shard_id=expert_shard_id,
                        )
                        loaded_params.add(name_mapped)
                        break
                    else:
                        raise ValueError(f"Unexpected GLM-5.3 DFly expert {name!r}")
                    continue
                if name not in params_dict:
                    raise ValueError(
                        f"Unexpected GLM-5.3 DFly weight {name!r}, "
                        f"shape={tuple(loaded_weight.shape)}"
                    )
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(name)
        return loaded_params
