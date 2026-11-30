# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-neutral DFly speculator.

DFly drafts a whole block per request in one forward: the bonus token of the
last verification step, followed by mask tokens, attends to context the target
already computed (its KV cache and sparse indices) rather than to a KV cache of
its own. A model family plugs in with a subclass that loads its draft model,
builds the query model and binds a `DFlyTargetContext` over the target's caches.
"""

from collections.abc import Callable
from copy import copy
from typing import Any, NamedTuple, Protocol

import torch
from torch import nn

from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
)
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.utils import AttentionGroup

from .inputs import prepare_dfly_inputs

logger = init_logger(__name__)

# KV connectors whose external hits only restore KV this engine computed and
# offloaded itself. The engine still computes each request's last prompt token,
# so the target hidden states and sparse indices DFly reads stay available.
# Connectors that hand KV over between engines (PD disaggregation) don't.
_LOCAL_KV_CONNECTORS = frozenset(
    {"DecodeBenchConnector", "OffloadingConnector", "SimpleCPUOffloadConnector"}
)


class DFlyTargetContext(Protocol):
    """The target caches a DFly draft reads, bound by the model family."""

    def validate_groups(self, kv_cache_config: KVCacheConfig) -> None:
        """Check the target layers the draft reads have allocated KV groups."""
        ...

    def validate_storage(self) -> None:
        """Check the allocated target KV storage has the layout the draft reads."""
        ...

    def update_indices(
        self,
        active: torch.Tensor,
        source_rows: torch.Tensor,
        anchors: torch.Tensor,
        padded_batch: int,
    ) -> None:
        """Map each request's source row of this target step to the rows the
        draft reads, outside the draft's CUDA graph."""
        ...


class DFlyProposeInputs(NamedTuple):
    """The `propose` inputs a DFly query block is built from: the target step's
    results and per-request sampling state."""

    query_start_loc: torch.Tensor
    positions: torch.Tensor
    idx_mapping: torch.Tensor
    num_sampled: torch.Tensor
    num_rejected: torch.Tensor
    last_sampled: torch.Tensor
    last_hidden_states: torch.Tensor
    # Copied to the speculator's fixed buffers, which graphs read.
    temperature: torch.Tensor
    seeds: torch.Tensor


class DFlySpeculator(DraftModelSpeculator):
    """Drafts a block of `num_speculative_tokens` per request from the target's
    caches. `load_draft_model` of a subclass sets `query_model`, a module whose
    forward takes `(input_ids, positions, target_hidden, active)` and returns
    the draft tokens, and `target`, its `DFlyTargetContext`."""

    can_reuse_target_attn_metadata = False

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        cache_dtype = vllm_config.cache_config.cache_dtype
        spec = vllm_config.speculative_config
        assert spec is not None
        if spec.kv_cache_dtype not in (None, "auto", cache_dtype):
            raise ValueError(
                "DFly reads the target's KV cache; omit "
                "speculative_config.kv_cache_dtype to inherit the target's"
            )
        kv_transfer = vllm_config.kv_transfer_config
        if (
            kv_transfer is not None
            and kv_transfer.kv_connector not in _LOCAL_KV_CONNECTORS
        ):
            raise ValueError(
                f"DFly does not support the {kv_transfer.kv_connector} KV "
                "connector; it supports local KV offloading only"
            )
        if (
            vllm_config.lora_config is not None
            or vllm_config.parallel_config.use_ubatching
        ):
            raise ValueError("DFly does not support LoRA or microbatching")
        super().__init__(vllm_config, device)
        if self.draft_model_config.uses_mrope:
            raise ValueError("DFly does not support M-RoPE draft positions")
        config = super().attn_vllm_config
        config.model_config = copy(self.draft_model_config)
        config.parallel_config = copy(vllm_config.parallel_config)
        config.parallel_config.enable_expert_parallel = False
        config.parallel_config.is_moe_model = False
        config.attention_config = copy(config.attention_config)
        config.attention_config.sparse_mla_force_mqa = True
        config.attention_config.use_non_causal = False
        config.compilation_config = copy(config.compilation_config)
        config.cache_config = vllm_config.cache_config
        config.quant_config = None
        self._draft_vllm_config = config
        self.num_query_per_req = self.num_speculative_steps + 1
        self.target_hidden_states = torch.zeros(
            self.max_num_reqs, self.hidden_size, dtype=self.dtype, device=device
        )
        self.active_requests = torch.zeros(
            self.max_num_reqs, dtype=torch.bool, device=device
        )
        # The target batch row of each request's last accepted token, and the
        # position of its bonus (anchor) query.
        self.source_rows = torch.zeros(
            self.max_num_reqs, dtype=torch.int64, device=device
        )
        self.anchors = torch.zeros(self.max_num_reqs, dtype=torch.int64, device=device)
        # Draft logits cache column of each step, as 0-d views.
        self._step_cols = torch.arange(
            self.num_speculative_steps, dtype=torch.int32, device=device
        )
        self.query_model: nn.Module | None = None
        self.target: DFlyTargetContext | None = None
        self.cudagraph_manager: CudaGraphManager | None = None
        self._storage_validated = False

    @property
    def attn_vllm_config(self) -> VllmConfig:
        return self._draft_vllm_config

    def set_attn(
        self,
        model_state: ModelState,
        kv_cache_config: KVCacheConfig,
        block_tables: BlockTables,
        target_input_buffers: InputBuffers,
        target_attn_groups: list[list[AttentionGroup]],
    ) -> None:
        if self.draft_attn_layer_names:
            names = sorted(self.draft_attn_layer_names)
            raise ValueError(
                "DFly drafts read the target's KV cache and own none, but the "
                f"draft registered attention layers {names}"
            )
        super().set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
        )
        assert self.target is not None
        self.target.validate_groups(kv_cache_config)
        self._storage_validated = False

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        # Every query block is a uniform batch of num_query_per_req tokens per
        # request, and the draft builds no attention metadata, so the whole
        # query step can be one FULL graph.
        width = self.num_query_per_req
        mode = (
            CUDAGraphMode.NONE
            if cudagraph_mode == CUDAGraphMode.NONE
            else CUDAGraphMode.FULL_DECODE_ONLY
        )
        self.cudagraph_manager = CudaGraphManager(
            self._draft_vllm_config,
            self.device,
            mode,
            decode_query_lens={
                width: min(self.max_num_reqs, self.max_num_tokens // width)
            },
        )

    @torch.inference_mode()
    def capture(self) -> None:
        manager = self.cudagraph_manager
        if manager is None or not manager.needs_capture():
            return
        assert self.target is not None
        self.target.validate_storage()
        self._storage_validated = True

        def create_forward_fn(
            desc: BatchExecutionDescriptor, warmup: bool
        ) -> Callable[[CUDAGraphMode], None]:
            count = desc.num_tokens
            batch = count // self.num_query_per_req
            self.block_tables.get_dummy_block_tables(batch)
            # An all-padding block: no context reads, no draft logits writes.
            self._prepare_query(self._dummy_propose_inputs(), 0, batch)

            def forward(cg_mode: CUDAGraphMode) -> None:
                self._run_query_model(count, cg_mode)

            return forward

        manager.capture(
            create_forward_fn, progress_bar_desc="Capturing DFly CUDA graphs"
        )

    def _dummy_propose_inputs(self) -> DFlyProposeInputs:
        """Placeholder inputs for dummy runs and capture; never read with
        `num_reqs=0`."""
        return DFlyProposeInputs(
            query_start_loc=self.input_buffers.query_start_loc,
            positions=self.input_buffers.positions,
            idx_mapping=self.idx_mapping,
            num_sampled=self.source_rows,
            num_rejected=self.source_rows,
            last_sampled=self.draft_tokens,
            last_hidden_states=self.target_hidden_states,
            temperature=self.temperature,
            seeds=self.seeds,
        )

    def _prepare_query(
        self, inputs: DFlyProposeInputs, num_reqs: int, padded_batch: int
    ) -> None:
        """Fill the query block and the rows the draft reads. Rows past
        `num_reqs` are padding, so `num_reqs=0` gives an all-padding block."""
        assert self.target is not None
        prepare_dfly_inputs(
            input_ids=self.input_buffers.input_ids,
            positions=self.input_buffers.positions,
            is_padding=self.input_buffers.is_padding,
            query_start_loc=self.input_buffers.query_start_loc,
            seq_lens=self.input_buffers.seq_lens,
            active=self.active_requests,
            source_rows=self.source_rows,
            anchors=self.anchors,
            target_hidden_out=self.target_hidden_states,
            mrope_positions=None,
            draft_idx_mapping=self.idx_mapping,
            out_temperature=self.temperature,
            out_seeds=self.seeds,
            target_query_start_loc=inputs.query_start_loc,
            target_positions=inputs.positions,
            idx_mapping=inputs.idx_mapping,
            num_sampled=inputs.num_sampled,
            num_rejected=inputs.num_rejected,
            last_sampled=inputs.last_sampled,
            target_hidden=inputs.last_hidden_states,
            mrope_delta=None,
            temperature=inputs.temperature,
            seeds=inputs.seeds,
            max_model_len=self.max_model_len_gpu,
            mask_token_id=self.model.config.mask_token_id,
            query_width=self.num_query_per_req,
            num_reqs=num_reqs,
            padded_batch=padded_batch,
        )
        self.target.update_indices(
            self.active_requests, self.source_rows, self.anchors, padded_batch
        )

    def _sample_step(self, step: int, hidden: torch.Tensor) -> torch.Tensor:
        """The draft tokens at query offset `step + 1` of every row."""
        if self.draft_logits is None:
            return greedy_argmax(self.model.compute_logits(hidden))
        batch = hidden.shape[0]
        # Draws are keyed by the position before the predicted token.
        pos = self.anchors[:batch] + step
        return gumbel_sample(
            self.model.compute_logits(hidden),
            self.idx_mapping[:batch],
            self.temperature,
            self.seeds,
            pos,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=self.draft_logits.values,
            logits_cache_col=self._step_cols[step],
            use_fp64=self.use_fp64_gumbel,
            logits_cache_row_mapping=self.draft_logits.row_mapping,
        )

    def _run_query_model(self, count: int, cg_mode: CUDAGraphMode) -> None:
        assert self.query_model is not None
        batch = count // self.num_query_per_req
        with set_forward_context(
            None,
            self._draft_vllm_config,
            num_tokens=count,
            cudagraph_runtime_mode=cg_mode,
            batch_descriptor=BatchDescriptor(num_tokens=count),
            is_padding=self.input_buffers.is_padding[:count],
        ):
            self.query_model(
                input_ids=self.input_buffers.input_ids[:count],
                positions=self.input_buffers.positions[:count],
                target_hidden=self.target_hidden_states[:batch],
                active=self.active_requests[:batch],
            )

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: DPSyncState | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        batch = input_batch.num_reqs
        query_width = self.num_query_per_req
        count = batch * query_width
        if count > self.max_num_tokens:
            raise ValueError("DFly query block exceeds max_num_batched_tokens")
        result = self.draft_tokens[:batch]
        if batch == 0 or num_speculative_tokens == 0:
            return result.fill_(-1)
        assert self.target is not None
        descriptor = BatchExecutionDescriptor(CUDAGraphMode.NONE, count, batch)
        if not dummy_run and self.cudagraph_manager is not None:
            descriptor = self.cudagraph_manager.dispatch(
                batch, count, uniform_token_count=query_width, num_active_loras=0
            )
        padded_count = descriptor.num_tokens
        assert padded_count % query_width == 0
        padded_batch = padded_count // query_width
        if not dummy_run and not self._storage_validated:
            self.target.validate_storage()
            self._storage_validated = True

        if dummy_run:
            inputs, num_reqs = self._dummy_propose_inputs(), 0
        else:
            inputs = DFlyProposeInputs(
                query_start_loc=input_batch.query_start_loc,
                positions=input_batch.positions,
                idx_mapping=input_batch.idx_mapping,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
                last_sampled=last_sampled,
                last_hidden_states=last_hidden_states,
                temperature=temperature,
                seeds=seeds,
            )
            num_reqs = batch
        self._prepare_query(inputs, num_reqs, padded_batch)

        if descriptor.cg_mode == CUDAGraphMode.FULL:
            # The inputs and indices above fill the persistent buffers the
            # graph reads.
            assert self.cudagraph_manager is not None
            self.cudagraph_manager.run_fullgraph(descriptor)
        else:
            self._run_query_model(padded_count, descriptor.cg_mode)
        return result
