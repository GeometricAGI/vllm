# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark drafts extended by copying from each request's own token history.

The draft model proposes its trained block. Then, for every request whose latest
tokens recur earlier in its own prompt or output with at least
``dspark_suffix_min_match`` tokens matching, and whose block is exactly what
followed that earlier occurrence, the drafts continue with what followed it, up
to ``num_speculative_tokens`` in all. Matching reads only the request's own
tokens and keeps nothing between steps or requests.

The block keeps DSpark's draft logits and confidences. The slots after it get
one-hot draft logits, so probabilistic rejection sampling stays exact, and the
configured confidence where copied or zero where filler, for adaptive
verification to trim them.
"""

from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.dspark.config import dspark_block_size
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
from vllm.v1.worker.gpu.spec_decode.suffix.speculator import _scan_chunk
from vllm.v1.worker.gpu.states import RequestState

_DEFAULT_CONFIDENCE = 0.9
# Longest match the scan measures, unless dspark_suffix_min_match is larger:
# longer ones tie, and the latest wins. On
# SWE-rebench trajectories 16 keeps 98% of depth 24's copy gain at a fraction
# of its scan time on 100k-token histories.
_MIN_SCAN_DEPTH = 16
_ONE_HOT_BLOCK = 4096
# Scan programs per step, shared by the batch's requests: within about 2 us of
# a grid sized to each step's histories, at 4-32 requests of 8k-100k tokens.
_SCAN_PROGRAMS = 4096
# Scan results reduced per iteration.
_REDUCE_CHUNK = 1024


@triton.jit
def _strided_scan_kernel(
    token_ids_ptr,  # *int32  [max_num_reqs, token_ids_stride]
    token_ids_stride,
    idx_mapping_ptr,  # *int  [B * idx_mapping_stride], -1 for an inert row
    idx_mapping_stride,
    total_len_ptr,  # *int32  [max_num_reqs]
    num_sampled_ptr,  # *int32  [B]
    scratch_ptr,  # *int64  [B, scratch_stride] (output)
    scratch_stride,
    Lp1,
    MAX_DEPTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Per (request, program p of P): the best `_scan_chunk` score over chunks
    p, p + P, ... of the request's history. The grid doesn't depend on the
    history's length, so a CUDA graph can capture it."""
    b = tl.program_id(0).to(tl.int64)
    p = tl.program_id(1)
    num_programs = tl.num_programs(1)
    req = tl.load(idx_mapping_ptr + b * idx_mapping_stride).to(tl.int64)
    best = tl.zeros((), tl.int64)
    if req >= 0:
        seq_len = tl.load(total_len_ptr + req)
        num_sampled = tl.load(num_sampled_ptr + b)
        row = token_ids_ptr + req * token_ids_stride
        num_chunks = (seq_len + BLOCK - 1) // BLOCK
        for blk in range(p, num_chunks, num_programs):
            score = _scan_chunk(
                row, seq_len.to(tl.int64), num_sampled, blk, Lp1, MAX_DEPTH, BLOCK
            )
            best = tl.maximum(best, score)
    tl.store(scratch_ptr + b * scratch_stride + p, best)


@triton.jit
def _extend_drafts_kernel(
    token_ids_ptr,  # *int32  [max_num_reqs, token_ids_stride]
    token_ids_stride,
    idx_mapping_ptr,  # *int  [B * idx_mapping_stride], -1 for an inert row
    idx_mapping_stride,
    total_len_ptr,  # *int32  [max_num_reqs]
    num_sampled_ptr,  # *int32  [B]
    scratch_ptr,  # *int64  [B, scratch_stride]
    scratch_stride,
    num_blocks,
    Lp1,
    draft_tokens_ptr,  # *int64  [B, K], DSpark's block in the first BLOCK_W
    draft_tokens_stride,
    conf_ptr,  # *fp32  [B, K], DSpark's block in the first BLOCK_W
    conf_stride,
    min_match,
    confidence,
    cache_ptr,  # [max_num_reqs, K, vocab_size] or None
    cache_stride_0,
    cache_stride_1,
    hot_ptr,  # *int64  [max_num_reqs, hot_stride]: each cache row's 0 column
    hot_stride,
    vocab_size,
    BLOCK_W: tl.constexpr,
    K: tl.constexpr,
    K_PO2: tl.constexpr,
    REDUCE_CHUNK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    req = tl.load(idx_mapping_ptr + b * idx_mapping_stride).to(tl.int64)
    if req < 0:
        # A CUDA graph's padding row: it must not touch a request's state.
        return
    seq_len = tl.load(total_len_ptr + req).to(tl.int64)
    num_sampled = tl.load(num_sampled_ptr + b)
    row = token_ids_ptr + req * token_ids_stride

    score = tl.zeros((), tl.int64)
    for start in range(0, num_blocks, REDUCE_CHUNK):
        nb = start + tl.arange(0, REDUCE_CHUNK).to(tl.int64)
        chunk = tl.load(
            scratch_ptr + b * scratch_stride + nb, mask=nb < num_blocks, other=0
        )
        score = tl.maximum(score, tl.max(chunk, axis=0))
    match_len = score // Lp1
    match_end = score - match_len * Lp1
    num_copies = tl.minimum(seq_len - match_end, K)
    may_extend = (match_len >= min_match) & (num_sampled > 0) & (num_copies > BLOCK_W)

    k = tl.arange(0, K_PO2).to(tl.int64)
    k_mask = k < K
    in_block = k < BLOCK_W
    tok_row = draft_tokens_ptr + b * draft_tokens_stride
    conf_row = conf_ptr + b * conf_stride
    dspark_tok = tl.load(tok_row + k, mask=in_block, other=0)
    dspark_conf = tl.load(conf_row + k, mask=in_block, other=0.0)
    filler = tl.load(tok_row + BLOCK_W - 1)
    copied = tl.load(
        row + match_end + k, mask=may_extend & (k < num_copies), other=-1
    ).to(tl.int64)
    # Extend only a block that the copy reproduces: the block stays DSpark's
    # own samples, and the copy only adds the positions after it.
    agrees = tl.sum((in_block & (copied != dspark_tok)).to(tl.int32), axis=0) == 0
    extend = may_extend & agrees
    is_copy = extend & (k >= BLOCK_W) & (k < num_copies)

    tok = tl.where(in_block, dspark_tok, tl.where(is_copy, copied, filler))
    conf = tl.where(in_block, dspark_conf, tl.where(is_copy, confidence, 0.0))
    tl.store(tok_row + k, tok, mask=k_mask)
    tl.store(conf_row + k, conf, mask=k_mask)

    if hot_ptr is not None:
        # The rows after the block are one-hot (see `init_one_hot_rows`) and
        # written only here: moving each row's 0 costs two stores, not a row.
        after = k_mask & ~in_block
        cache_row = cache_ptr + req * cache_stride_0 + k * cache_stride_1
        hot = hot_ptr + req * hot_stride + k
        old = tl.load(hot, mask=after, other=0)
        neg_inf = tl.full([K_PO2], float("-inf"), cache_ptr.dtype.element_ty)
        zero = tl.zeros([K_PO2], cache_ptr.dtype.element_ty)
        old_valid = (old >= 0) & (old < vocab_size)
        tl.store(cache_row + old, neg_inf, mask=after & old_valid & (old != tok))
        tl.store(cache_row + tok, zero, mask=after & (tok >= 0) & (tok < vocab_size))
        tl.store(hot, tok, mask=after)


def init_one_hot_rows(draft_logits: torch.Tensor, block_size: int) -> torch.Tensor:
    """Make the draft-logits rows after the block one-hot at token 0, and
    return the tracker of each row's 0 column that `extend_dspark_drafts` keeps
    current. Only the extension may write those rows afterwards."""
    draft_logits[:, block_size:].fill_(float("-inf"))
    draft_logits[:, block_size:, 0] = 0.0
    return torch.zeros(
        draft_logits.shape[:2], dtype=torch.int64, device=draft_logits.device
    )


@triton.jit
def _one_hot_draft_logits_kernel(
    cache_ptr,  # [max_num_reqs, K, vocab_size]
    cache_stride_0,
    cache_stride_1,
    idx_mapping_ptr,  # *int  [B * idx_mapping_stride], -1 for an inert row
    idx_mapping_stride,
    draft_tokens_ptr,  # *int64  [B, K]
    draft_tokens_stride,
    vocab_size,
    BLOCK_W: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """One-hot rows for every slot after DSpark's block, filler included: an
    adaptive budget above the copied drafts can still verify filler."""
    b = tl.program_id(0).to(tl.int64)
    k = BLOCK_W + tl.program_id(1).to(tl.int64)
    req = tl.load(idx_mapping_ptr + b * idx_mapping_stride).to(tl.int64)
    if req < 0:
        return
    token = tl.load(draft_tokens_ptr + b * draft_tokens_stride + k)
    cols = tl.program_id(2).to(tl.int64) * BLOCK_V + tl.arange(0, BLOCK_V)
    values = tl.where(cols == token, 0.0, float("-inf"))
    tl.store(
        cache_ptr + req * cache_stride_0 + k * cache_stride_1 + cols,
        values.to(cache_ptr.dtype.element_ty),
        mask=cols < vocab_size,
    )


def extend_dspark_drafts(
    token_ids: torch.Tensor,
    total_len: torch.Tensor,
    idx_mapping: torch.Tensor,
    num_sampled: torch.Tensor,
    draft_tokens: torch.Tensor,
    confidences: torch.Tensor,
    draft_logits: torch.Tensor | None,
    one_hot_tokens: torch.Tensor | None,
    scratch: torch.Tensor,
    *,
    num_reqs: int,
    idx_mapping_stride: int = 1,
    block_size: int,
    min_match: int,
    confidence: float,
    max_depth: int,
    scan_block: int,
    max_model_len: int,
) -> None:
    """Extend the batch-ordered drafts of `num_reqs` rows past DSpark's block,
    in place. A CUDA graph can capture it: no launch depends on the histories.

    `token_ids` [max_num_reqs, >= max_model_len] and `total_len` [max_num_reqs]
    hold each request's history. Row b's request is
    `idx_mapping[b * idx_mapping_stride]`, or -1 for a row to leave alone.
    `draft_tokens` (int64) and `confidences` (fp32) are [>= B, K] with DSpark's
    block in the first `block_size` columns. `draft_logits` [max_num_reqs, K,
    vocab] gets one-hot rows for every slot after the block: by moving each
    row's 0 if `one_hot_tokens` (from `init_one_hot_rows`) tracks it, else by
    rewriting the rows. `scratch` (int64) [>= B, >= 1] is a work buffer; up to
    `_SCAN_PROGRAMS` columns are used.
    """
    assert one_hot_tokens is None or draft_logits is not None
    # Logits the extend kernel keeps one-hot itself.
    cache = draft_logits if one_hot_tokens is not None else None
    num_steps = draft_tokens.shape[1]
    programs_per_req = min(scratch.shape[1], max(1, _SCAN_PROGRAMS // num_reqs))
    lp1 = max_model_len + 1
    _strided_scan_kernel[(num_reqs, programs_per_req)](
        token_ids,
        token_ids.stride(0),
        idx_mapping,
        idx_mapping_stride,
        total_len,
        num_sampled,
        scratch,
        scratch.stride(0),
        lp1,
        MAX_DEPTH=max_depth,
        BLOCK=scan_block,
        num_warps=4,
    )
    _extend_drafts_kernel[(num_reqs,)](
        token_ids,
        token_ids.stride(0),
        idx_mapping,
        idx_mapping_stride,
        total_len,
        num_sampled,
        scratch,
        scratch.stride(0),
        programs_per_req,
        lp1,
        draft_tokens,
        draft_tokens.stride(0),
        confidences,
        confidences.stride(0),
        min_match,
        confidence,
        cache,
        cache.stride(0) if cache is not None else 0,
        cache.stride(1) if cache is not None else 0,
        one_hot_tokens,
        one_hot_tokens.stride(0) if one_hot_tokens is not None else 0,
        cache.shape[-1] if cache is not None else 0,
        BLOCK_W=block_size,
        K=num_steps,
        K_PO2=triton.next_power_of_2(num_steps),
        REDUCE_CHUNK=_REDUCE_CHUNK,
        num_warps=4,
    )
    if draft_logits is None or one_hot_tokens is not None:
        return
    vocab_size = draft_logits.shape[-1]
    _one_hot_draft_logits_kernel[
        (num_reqs, num_steps - block_size, triton.cdiv(vocab_size, _ONE_HOT_BLOCK))
    ](
        draft_logits,
        draft_logits.stride(0),
        draft_logits.stride(1),
        idx_mapping,
        idx_mapping_stride,
        draft_tokens,
        draft_tokens.stride(0),
        vocab_size,
        BLOCK_W=block_size,
        BLOCK_V=_ONE_HOT_BLOCK,
        num_warps=4,
    )


class DSparkSuffixSpeculator(DSparkSpeculator):
    _speculator_name = "DSpark"

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        req_states: RequestState,
    ):
        super().__init__(vllm_config, device)
        spec = self.speculative_config
        assert spec.dspark_suffix_min_match is not None
        self.req_states = req_states
        self.min_match = spec.dspark_suffix_min_match
        self.confidence = (
            spec.dspark_suffix_confidence
            if spec.dspark_suffix_confidence is not None
            else _DEFAULT_CONFIDENCE
        )
        self.max_depth = max(self.min_match, _MIN_SCAN_DEPTH)
        max_model_len = self.max_model_len
        self.scan_block = 256 if max_model_len >= 1024 else 128
        self.scratch = torch.zeros(
            (self.max_num_reqs, _SCAN_PROGRAMS), dtype=torch.int64, device=device
        )
        # This step's num_sampled, where the captured draft step reads it.
        self.num_sampled_buf = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=device
        )
        if self.draft_watermarker is not None:
            raise ValueError("dspark_suffix_min_match does not support watermarking.")
        # See init_one_hot_rows; set in load_model.
        self.one_hot_tokens: torch.Tensor | None = None
        # Until a new request's confidences arrive, adaptive verification
        # budgets for the block alone: unextended slots past it never survive.
        self.num_initial_drafts = self.num_speculative_steps

    def _num_draft_model_steps(self) -> int:
        block_size = dspark_block_size(self.speculative_config)
        assert block_size is not None and block_size < self.num_output_steps
        return block_size

    def load_model(self, target_model: torch.nn.Module) -> None:
        super().load_model(target_model)
        if not self.use_confidence_head:
            raise ValueError(
                "dspark_suffix_min_match needs a DSpark draft with a confidence head."
            )
        if self.draft_logits is not None and self.draft_logits.row_mapping is not None:
            raise ValueError(
                "dspark_suffix_min_match does not support batch-sharded sampling."
            )
        if hasattr(self.model, "sample_sequential"):
            raise ValueError(
                "dspark_suffix_min_match does not support a fused Markov sampler."
            )
        # Under PCP, rank 0's draft logits overwrite the other ranks' rows
        # (PCPManager.sync_drafts), so those ranks can't track the rows' 0s.
        if (
            self.draft_logits is not None
            and self.vllm_config.parallel_config.prefill_context_parallel_size == 1
        ):
            self.one_hot_tokens = init_one_hot_rows(
                self.draft_logits.values, self.num_speculative_steps
            )

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        # Part of the draft step a CUDA graph captures. Padding rows have
        # sample_idx_mapping -1, which the extension leaves alone.
        super()._generate_draft(
            num_reqs,
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        extend_dspark_drafts(
            self.req_states.all_token_ids.gpu,
            self.req_states.total_len.gpu,
            # A row's first sample holds its request.
            self.sample_idx_mapping,
            self.num_sampled_buf,
            self.draft_tokens,
            self.draft_token_confidence_probs,
            self.draft_logits.values if self.draft_logits is not None else None,
            self.one_hot_tokens,
            self.scratch,
            num_reqs=num_reqs,
            idx_mapping_stride=self.num_speculative_steps,
            block_size=self.num_speculative_steps,
            min_match=self.min_match,
            confidence=self.confidence,
            max_depth=self.max_depth,
            scan_block=self.scan_block,
            max_model_len=self.max_model_len,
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
        num_reqs = input_batch.num_reqs
        self.num_sampled_buf[:num_reqs].copy_(num_sampled[:num_reqs])
        return super().propose(
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            dp_sync_state=dp_sync_state,
            dummy_run=dummy_run,
            skip_attn_for_dummy_run=skip_attn_for_dummy_run,
            mm_inputs=mm_inputs,
            is_profile=is_profile,
            num_speculative_tokens=num_speculative_tokens,
        )
