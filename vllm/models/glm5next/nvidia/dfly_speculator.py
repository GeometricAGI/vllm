# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash DFly2 proposal over read-only target caches."""

from collections.abc import Callable
from copy import copy

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.config.kernel import NATIVE_MEGA_MOE_BACKENDS
from vllm.logger import init_logger
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.models.glm5next.common.attention import Glm5NextMLAAttention
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.spec_decode.dfly.speculator import DFlySpeculator
from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
    get_target_lm_head,
    maybe_share_target_embed,
    share_target_lm_head,
)

from .dfly import Glm5NextDFlyForCausalLM
from .ops.dfly import LATENT_DIM, gather_dfly_context

logger = init_logger(__name__)


class Glm5NextDFlyTargetContext:
    """The target KV caches and top-k picks each draft layer reads.

    Each paired target index layer snapshots the shared top-k buffer right
    after its indexer writes it; later target layers overwrite the buffer.
    """

    def __init__(self, target: nn.Module, draft: Glm5NextDFlyForCausalLM) -> None:
        language_model = (
            target.get_language_model()
            if hasattr(target, "get_language_model")
            else target
        )
        layers = language_model.model.layers
        self.contexts = draft.model.contexts()
        dfly = draft.dfly_config
        self.sources = []
        self.snapshots = []
        for kv_layer, index_layer in zip(
            dfly.target_kv_layers, dfly.target_index_layers
        ):
            source, indexer = layers[kv_layer].self_attn, layers[index_layer].self_attn
            if not isinstance(source, Glm5NextMLAAttention) or not isinstance(
                indexer, Glm5NextMLAAttention
            ):
                raise ValueError("GLM-5.3 DFly target layers must be sparse MLA")
            wrapper = indexer.mla_attn
            if (
                indexer.indexer is None
                or wrapper.skip_topk
                or wrapper.topk_indices_buffer is None
            ):
                raise ValueError(
                    f"GLM-5.3 DFly target index layer {index_layer} must run its "
                    "own indexer"
                )
            if wrapper.topk_indices_buffer.shape[1] < self.contexts[0].history:
                raise ValueError(
                    f"GLM-5.3 DFly target index layer {index_layer} keeps "
                    f"{wrapper.topk_indices_buffer.shape[1]} top-k columns, fewer "
                    f"than the draft reads ({self.contexts[0].history})"
                )
            if wrapper.topk_snapshot is None:
                wrapper.topk_snapshot = torch.full_like(wrapper.topk_indices_buffer, -1)
            mla = source.mla_attn.mla_attn
            if getattr(mla, "hisparse_cache", None) is not None:
                raise ValueError("GLM-5.3 DFly cannot read a HiSparse target cache")
            self.sources.append(mla)
            self.snapshots.append(wrapper.topk_snapshot)
        self.source_rows = torch.full(
            (self.contexts[0].kv.shape[0],),
            -1,
            dtype=torch.int64,
            device=self.contexts[0].kv.device,
        )
        self.tables: list[tuple[torch.Tensor, int]] | None = None

    def _groups(self, config: KVCacheConfig) -> dict[str, int]:
        return {
            name: gid
            for gid, group in enumerate(config.kv_cache_groups)
            for name in group.layer_names
        }

    def validate_groups(self, kv_cache_config: KVCacheConfig) -> None:
        groups = self._groups(kv_cache_config)
        for source in self.sources:
            if source.layer_name not in groups:
                raise ValueError(
                    f"GLM-5.3 DFly target KV layer {source.layer_name} has no "
                    "allocated cache group"
                )

    def bind_tables(
        self, kv_cache_config: KVCacheConfig, block_tables: BlockTables
    ) -> None:
        groups = self._groups(kv_cache_config)
        self.tables = [
            (
                # Block tables index blocks of the KV cache group's size.
                block_tables.input_block_tables[groups[source.layer_name]],
                block_tables.block_sizes[groups[source.layer_name]],
            )
            for source in self.sources
        ]

    def validate_storage(self) -> None:
        assert self.tables is not None
        for source, (_, block_size) in zip(self.sources, self.tables):
            cache = source.kv_cache
            if (
                cache.dim() != 3
                or cache.shape[-1] != LATENT_DIM
                or cache.dtype not in (torch.uint8, torch.float8_e4m3fn, torch.bfloat16)
            ):
                raise ValueError(
                    "GLM-5.3 DFly requires BF16 or FP8 512-wide MLA target KV, got "
                    f"{cache.dtype} cache shape {tuple(cache.shape)}"
                )
            # The gather maps a position to its block with the block table,
            # so a cache block must hold one block table entry's tokens.
            if (
                cache.shape[1] != block_size
                or cache.stride(1) != LATENT_DIM
                or cache.stride(2) != 1
            ):
                raise ValueError(
                    "GLM-5.3 DFly requires KV cache blocks of the block table's "
                    f"{block_size} tokens, got cache shape {tuple(cache.shape)} "
                    f"stride {cache.stride()}"
                )

    def update_indices(
        self,
        active: torch.Tensor,
        source_rows: torch.Tensor,
        anchors: torch.Tensor,
        padded_batch: int,
    ) -> None:
        self.source_rows[:padded_batch].copy_(source_rows[:padded_batch])

    def gather(self, active: torch.Tensor, anchors: torch.Tensor, batch: int) -> None:
        for i, (context, source, snapshot) in enumerate(
            zip(self.contexts, self.sources, self.snapshots)
        ):
            kv, indices = context.kv[:batch], context.indices[:batch]
            # Memory profiling precedes allocation of the target KV caches.
            if self.tables is None:
                indices.fill_(-1)
                kv.zero_()
                continue
            table, block_size = self.tables[i]
            gather_dfly_context(
                source.kv_cache,
                table,
                block_size,
                source._k_scale,
                snapshot,
                self.source_rows,
                anchors,
                active,
                kv,
                indices,
                history=context.history,
                window=context.window,
                query_width=context.query_width,
            )


class Glm5NextDFlyQueryModel(nn.Module):
    """The query block forward: backbone, then slot-by-slot correction and
    sampling."""

    def __init__(
        self,
        model: Glm5NextDFlyForCausalLM,
        draft_tokens: torch.Tensor,
        block_keys: torch.Tensor,
        sample_fn: Callable[[int, torch.Tensor], torch.Tensor],
        target: Glm5NextDFlyTargetContext,
        anchors: torch.Tensor,
    ) -> None:
        super().__init__()
        self.model = model
        self.query_width = model.model.query_width
        self.sample_fn = sample_fn
        self.target = target
        self.register_buffer("draft_tokens", draft_tokens, persistent=False)
        self.register_buffer("block_keys", block_keys, persistent=False)
        self.register_buffer("anchors", anchors, persistent=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden: torch.Tensor,
        active: torch.Tensor,
    ) -> torch.Tensor:
        batch = active.shape[0]
        width = self.query_width
        self.target.gather(active, self.anchors, batch)
        embeddings = self.model.embed_input_ids(input_ids)
        # Slot 0 and the first correction step read the unfused anchor embedding.
        anchor_embeds = embeddings[::width].clone()
        embeddings[::width] = self.model.model.mtp_fusion(anchor_embeds, target_hidden)
        hidden = self.model.model(embeddings).view(batch, width, -1)
        correction = self.model.model.hidden_correction
        block_keys = self.block_keys[:batch]
        correction.write_slot0_block_key(hidden[:, 0], anchor_embeds, block_keys)
        previous_embed = anchor_embeds
        for step in range(width - 1):
            corrected = correction(
                hidden[:, step + 1], previous_embed, block_keys, step + 1
            )
            previous = self.sample_fn(step, corrected)
            self.draft_tokens[:batch, step] = torch.where(active, previous, -1)
            if step + 2 < width:
                previous_embed = self.model.embed_input_ids(previous)
        return self.draft_tokens[:batch]


class Glm5NextDFlySpeculator(DFlySpeculator):
    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        super().__init__(vllm_config, device)
        config = self._draft_vllm_config
        config.parallel_config.is_moe_model = True
        config.parallel_config.enable_eplb = False
        config.parallel_config.eplb_config = copy(config.parallel_config.eplb_config)
        config.parallel_config.eplb_config.num_redundant_experts = 0
        config.kernel_config = copy(config.kernel_config)
        # The draft's BF16 experts run the default MoE kernels.
        if config.kernel_config.moe_backend in NATIVE_MEGA_MOE_BACKENDS:
            config.kernel_config.moe_backend = "auto"

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        config = self._draft_vllm_config
        # The draft is BF16 whatever the target's quantization.
        config.quant_config = None
        draft = get_model(
            vllm_config=config,
            model_config=self.draft_model_config,
            load_config=get_draft_load_config(config),
            prefix="dfly",
        )
        if not isinstance(draft, Glm5NextDFlyForCausalLM):
            raise TypeError("GLM-5.3 DFly requires Glm5NextDFlyForCausalLM")
        target = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model")
            else target_model
        )
        maybe_share_target_embed(draft, draft.model, target.model)
        head = share_target_lm_head(
            draft, get_target_lm_head(target_model, target), quantization=None
        )
        if head is None or draft.model.embed_tokens is None:
            raise ValueError("GLM-5.3 DFly requires the target embedding and LM head")
        if (
            head.weight.dtype != torch.bfloat16
            or draft.model.embed_tokens.weight.dtype != torch.bfloat16
        ):
            raise ValueError("GLM-5.3 DFly shared embedding and LM head must be BF16")
        draft.logits_processor.head_dtype = self.vllm_config.model_config.head_dtype
        block_keys = torch.zeros(
            self.max_num_reqs,
            self.num_query_per_req,
            draft.config.kv_lora_rank,
            dtype=self.dtype,
            device=self.device,
        )
        self.target = Glm5NextDFlyTargetContext(target_model, draft)
        self.query_model = Glm5NextDFlyQueryModel(
            draft,
            self.draft_tokens,
            block_keys,
            self._sample_step,
            self.target,
            self.anchors,
        )
        dfly = draft.dfly_config
        logger.info(
            "GLM-5.3 DFly2: %d layers, %d draft tokens, target KV/index %s/%s, "
            "correction source layer %d",
            len(draft.model.layers),
            self.num_speculative_steps,
            list(dfly.target_kv_layers),
            list(dfly.target_index_layers),
            dfly.attentive_source_layer,
        )
        return draft

    def set_attn(
        self,
        model_state,
        kv_cache_config,
        block_tables,
        target_input_buffers,
        target_attn_groups,
    ):
        super().set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
        )
        assert isinstance(self.target, Glm5NextDFlyTargetContext)
        self.target.bind_tables(kv_cache_config, block_tables)
