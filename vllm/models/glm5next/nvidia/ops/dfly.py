# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash DFly2 context gather."""

import torch

from vllm.triton_utils import tl, triton

# Width of a GLM-5.3 NoPE MLA KV record: the 512-wide latent, no RoPE part.
LATENT_DIM = 512
# The FlashMLA sparse kernel reads index rows in tiles of this many keys.
INDEX_ALIGNMENT = 128


@triton.jit
def _gather_context(
    cache,
    block_table,
    topk,
    source_rows,
    anchors,
    active,
    k_scale,
    output,
    indices,
    CACHE_STRIDE: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    FP8: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    TABLE_ROWS: tl.constexpr,
    TABLE_COLS: tl.constexpr,
    TOPK_STRIDE: tl.constexpr,
    TOPK_ROWS: tl.constexpr,
    HISTORY: tl.constexpr,
    WINDOW: tl.constexpr,
    QUERY_WIDTH: tl.constexpr,
    OUTPUT_STRIDE: tl.constexpr,
    INDEX_STRIDE: tl.constexpr,
    TAIL: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
    DIM: tl.constexpr,
):
    context = HISTORY + WINDOW
    request = tl.program_id(0) // context
    column = tl.program_id(0) % context
    enabled = tl.load(active + request) & (request < TABLE_ROWS)
    anchor = tl.load(anchors + request)
    window_start = anchor - WINDOW
    row = tl.load(source_rows + request)
    is_history = column < HISTORY
    picked = tl.load(
        topk + row.to(tl.int64) * TOPK_STRIDE + column,
        enabled & is_history & (row >= 0) & (row < TOPK_ROWS),
        other=-1,
    )
    # The top-k history stops where the local window starts.
    picked = tl.where(picked < window_start, picked, -1)
    position = tl.where(is_history, picked, window_start + column - HISTORY)
    logical_block = position // CACHE_BLOCK
    valid = (
        enabled & (position >= 0) & (position < anchor) & (logical_block < TABLE_COLS)
    )
    block = tl.load(
        block_table + request.to(tl.int64) * TABLE_STRIDE + logical_block,
        valid,
        other=-1,
    )
    valid &= (block >= 0) & (block < NUM_BLOCKS)
    record = cache + block.to(tl.int64) * CACHE_STRIDE + (position % CACHE_BLOCK) * DIM
    dim = tl.arange(0, DIM)
    if FP8:
        # Per-tensor scaled e4m3, as concat_and_cache_mla writes it.
        value = tl.load(record + dim, valid, other=0).to(tl.float8e4nv, bitcast=True)
        result = value.to(tl.float32) * tl.load(k_scale)
    else:
        result = tl.load(record + dim, valid, other=0).to(tl.float32)
    output_row = request.to(tl.int64) * OUTPUT_STRIDE + column
    tl.store(output + output_row * DIM + dim, result)
    tl.store(
        indices + request.to(tl.int64) * INDEX_STRIDE + column,
        tl.where(valid, output_row, -1),
    )
    if column == 0:
        # The query block follows the context; the draft writes its KV before
        # attending. Index columns past the block are padding.
        tail = tl.arange(0, TAIL_BLOCK)
        index = context + tail
        query_row = request.to(tl.int64) * OUTPUT_STRIDE + index
        tl.store(
            indices + request.to(tl.int64) * INDEX_STRIDE + index,
            tl.where(enabled & (tail < QUERY_WIDTH), query_row, -1),
            tail < TAIL,
        )


def gather_dfly_context(
    cache: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    k_scale: torch.Tensor,
    topk: torch.Tensor,
    source_rows: torch.Tensor,
    anchors: torch.Tensor,
    active: torch.Tensor,
    output: torch.Tensor,
    indices: torch.Tensor,
    *,
    history: int,
    window: int,
    query_width: int,
) -> None:
    """Gather each request's context latent KV into a request-local BF16 buffer.

    Row `r` of `output` holds `history` top-k picks of the target step row
    `source_rows[r]` that precede the local window, then the `window` positions
    before `anchors[r]`, then `query_width` query-block rows that the caller
    fills. `indices` gets each valid context row's flat `output` row, the query
    block's rows, and -1 elsewhere: for rejected or padding picks, inactive
    requests and rows without a block table, which also gather zero KV.
    """
    if cache.dim() != 3 or cache.shape[-1] != LATENT_DIM:
        raise ValueError(
            f"GLM-5.3 DFly requires {LATENT_DIM}-wide MLA KV records, got cache "
            f"shape {tuple(cache.shape)}"
        )
    if cache.dtype in (torch.uint8, torch.float8_e4m3fn):
        fp8 = True
        cache = cache.view(torch.uint8)
    elif cache.dtype == torch.bfloat16:
        fp8 = False
    else:
        raise ValueError(f"GLM-5.3 DFly cannot read a {cache.dtype} KV cache")
    assert cache.stride(1) == LATENT_DIM and cache.stride(2) == 1
    assert output.shape[-1] == LATENT_DIM and output.stride(-1) == 1
    assert output.stride(1) == LATENT_DIM and indices.stride(1) == 1
    assert topk.stride(1) == 1 and block_table.stride(1) == 1
    context = history + window
    assert history <= topk.shape[1]
    assert context + query_width <= output.shape[1] <= indices.shape[1]
    batch = output.shape[0]
    tail = indices.shape[1] - context
    _gather_context[(batch * context,)](
        cache,
        block_table,
        topk,
        source_rows,
        anchors,
        active,
        k_scale,
        output,
        indices,
        CACHE_STRIDE=cache.stride(0),
        CACHE_BLOCK=block_size,
        NUM_BLOCKS=cache.shape[0],
        FP8=fp8,
        TABLE_STRIDE=block_table.stride(0),
        TABLE_ROWS=block_table.shape[0],
        TABLE_COLS=block_table.shape[1],
        TOPK_STRIDE=topk.stride(0),
        TOPK_ROWS=topk.shape[0],
        HISTORY=history,
        WINDOW=window,
        QUERY_WIDTH=query_width,
        OUTPUT_STRIDE=output.stride(0) // LATENT_DIM,
        INDEX_STRIDE=indices.stride(0),
        TAIL=tail,
        TAIL_BLOCK=triton.next_power_of_2(tail),
        DIM=LATENT_DIM,
        num_warps=4,
    )
