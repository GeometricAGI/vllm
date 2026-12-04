# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``apply_candidate_mask_strided`` against the shared ``apply_candidate_mask``.

The strided mask is what the decode path runs: its logits are sized to
``max_model_len``, so it stops at each row's end instead of sanitizing the
whole width. Every decode top-k bounds its scan by the same ends, so the
contract is agreement over ``[0, end)`` and an untouched tail past the tile
holding ``end``.
"""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Triton kernels need a GPU"
)

BLOCK_SIZE = 8
# Above MASK_GRID_COLS (128) tiles of 1024 columns the programs stride; below
# it the grid is clamped to the tile count. The widths straddle 128 * 1024.
NARROW = 8192
WIDE = 262144


def _inputs(rows, width, ends, starts=None, *, col_stride=1, topk_blocks=64):
    torch.manual_seed(0)
    # A column stride > 1 keeps the kernels honest about stride_col.
    logits = torch.randn(rows, width * col_stride, device="cuda")[:, ::col_stride]
    logits[0, : min(16, width)] = 0.0
    if rows > 2:
        logits[2, 5] = float("nan")
    row_ke = torch.tensor(ends, device="cuda", dtype=torch.int32)
    row_ks = (
        torch.tensor(starts, device="cuda", dtype=torch.int32)
        if starts is not None
        else None
    )
    nblocks = (width + BLOCK_SIZE - 1) // BLOCK_SIZE
    candidates = torch.randint(
        0, nblocks, (rows, topk_blocks), device="cuda", dtype=torch.int32
    )
    # -1 is the "no block" sentinel the selector emits for short rows.
    candidates[:, ::7] = -1
    return logits, row_ks, row_ke, candidates


def _run_both(logits, row_ks, row_ke, candidates, row_repeat=1):
    from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
        apply_candidate_mask,
        apply_candidate_mask_strided,
    )

    ref = logits.clone()
    got = logits.clone()
    apply_candidate_mask(ref, row_ks, row_ke, candidates, BLOCK_SIZE, row_repeat)
    apply_candidate_mask_strided(
        got, row_ks, row_ke, candidates, BLOCK_SIZE, row_repeat
    )
    return ref, got


def _assert_agrees_within_ends(ref, got, row_ke, row_repeat=1):
    for row in range(ref.shape[0]):
        end = int(row_ke[row // row_repeat])
        if end <= 0:
            continue
        torch.testing.assert_close(
            got[row, :end],
            ref[row, :end],
            rtol=0,
            atol=0,
            equal_nan=True,
            msg=lambda m, r=row, e=end: f"row {r} differs within [0, {e}): {m}",
        )


@pytest.mark.parametrize("width", [NARROW, WIDE])
@pytest.mark.parametrize("col_stride", [1, 2])
def test_matches_shared_kernel_ragged_ends(width, col_stride):
    """Ends on and around tile boundaries, plus the empty and full rows."""
    ends = [0, 1, 1023, 1024, 1025, width - 1, width, width // 2]
    logits, row_ks, row_ke, candidates = _inputs(
        len(ends), width, ends, col_stride=col_stride
    )
    ref, got = _run_both(logits, row_ks, row_ke, candidates)
    _assert_agrees_within_ends(ref, got, row_ke)


def test_matches_shared_kernel_with_starts():
    """Non-zero starts are honoured, though decode passes none."""
    ends = [0, 64, 4096, 8192]
    logits, row_ks, row_ke, candidates = _inputs(
        len(ends), NARROW, ends, starts=[0, 7, 1024, 3]
    )
    ref, got = _run_both(logits, row_ks, row_ke, candidates)
    _assert_agrees_within_ends(ref, got, row_ke)


def test_matches_shared_kernel_model_shape():
    """DeepSeek-V4.1-Flash decode: 2048 candidate blocks of 8 columns."""
    ends = [0, 1, 2048, 15000, 16384, 32000, 131073, WIDE] * 4
    logits, row_ks, row_ke, candidates = _inputs(
        len(ends), WIDE, ends, topk_blocks=2048
    )
    ref, got = _run_both(logits, row_ks, row_ke, candidates)
    _assert_agrees_within_ends(ref, got, row_ke)


def test_matches_shared_kernel_row_repeat():
    """Speculative decode: next_n logit rows share one bound."""
    row_repeat = 4
    ends = [0, 1025, WIDE]
    logits, row_ks, row_ke, candidates = _inputs(len(ends) * row_repeat, WIDE, ends)
    ref, got = _run_both(logits, row_ks, row_ke, candidates, row_repeat)
    _assert_agrees_within_ends(ref, got, row_ke, row_repeat)


def test_matches_shared_kernel_candidates_past_width():
    """Candidates past the logits width keep the row's last column."""
    width = NARROW
    ends = [width, width, width - 1, 4096]
    logits, row_ks, row_ke, candidates = _inputs(len(ends), width, ends)
    nblocks = width // BLOCK_SIZE
    candidates[0, 3] = nblocks + 5
    candidates[2, 3] = nblocks
    candidates[3, 3] = nblocks + 1
    # Row 1 has no out-of-range candidate and must not keep its last column
    # unless that block was selected.
    candidates[1][candidates[1] == nblocks - 1] = 0
    ref, got = _run_both(logits, row_ks, row_ke, candidates)
    _assert_agrees_within_ends(ref, got, row_ke)
    assert got[0, width - 1] == logits[0, width - 1]
    assert got[1, width - 1] == float("-inf")


def test_leaves_columns_past_end_untouched():
    """Skipping the tail is the point; restoring full-width writes fails here."""
    from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
        MASK_TILE,
        apply_candidate_mask_strided,
    )

    ends = [0, 1, 1025, WIDE // 2]
    logits, row_ks, row_ke, candidates = _inputs(len(ends), WIDE, ends)
    sentinel = 1.5
    logits.fill_(sentinel)
    apply_candidate_mask_strided(logits, row_ks, row_ke, candidates, BLOCK_SIZE, 1)
    for row, end in enumerate(ends):
        touched = min(-(-end // MASK_TILE) * MASK_TILE, WIDE)
        tail = logits[row, touched:]
        assert torch.equal(tail, torch.full_like(tail, sentinel)), (
            f"row {row} (end {end}) was written past column {touched}"
        )


def test_cudagraph_replay_tracks_changing_ends():
    """The grid comes from shapes only, so a FULL capture stays valid when the
    ends change between replays."""
    from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
        apply_candidate_mask,
        apply_candidate_mask_strided,
    )

    logits, row_ks, row_ke, candidates = _inputs(4, WIDE, [1024, 4096, 8192, 2048])
    base = logits.clone()
    # Compile outside the capture.
    apply_candidate_mask_strided(
        logits.clone(), row_ks, row_ke, candidates, BLOCK_SIZE, 1
    )
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        apply_candidate_mask_strided(logits, row_ks, row_ke, candidates, BLOCK_SIZE, 1)

    for replay_ends in ([1, 131072, WIDE, 0], [WIDE, 1025, 3, 65536]):
        row_ke.copy_(torch.tensor(replay_ends, device="cuda", dtype=row_ke.dtype))
        logits.copy_(base)
        graph.replay()
        torch.accelerator.synchronize()
        ref = base.clone()
        apply_candidate_mask(ref, row_ks, row_ke, candidates, BLOCK_SIZE, 1)
        _assert_agrees_within_ends(ref, logits, row_ke)


@pytest.mark.parametrize(
    "backend", ["persistent", "cooperative", "deep_select", "flashinfer", "per_row"]
)
def test_decode_topk_ignores_columns_past_end(backend, workspace_init):
    """What makes skipping the tail sound: each decode top-k reads only
    ``[0, end)``. Large values left past the end must not change the selection
    against the shared kernel's fully sanitized rows."""
    from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
        apply_candidate_mask,
        apply_candidate_mask_strided,
    )
    from vllm.model_executor.layers.indexer_topk import get_indexer_topk

    top_k = 512
    ends = [1, 513, 2048, 5000, 40000, 100000, WIDE - 7, WIDE]
    logits, _, row_ke, _ = _inputs(len(ends), WIDE, ends)
    # No NaN here: DeepSelect mishandles NaN rows whatever the mask does, which
    # is why the decode path keeps the shared mask for it.
    logits[2, 5] = 0.25
    # Candidates inside each row, enough that every row's top-k is finite.
    candidates = torch.stack(
        [
            torch.randint(0, max(1, -(-e // BLOCK_SIZE)), (2048,), device="cuda")
            for e in ends
        ]
    ).to(torch.int32)
    for row, end in enumerate(ends):
        logits[row, end:] = 1e30
    ref, got = logits.clone(), logits.clone()
    apply_candidate_mask(ref, None, row_ke, candidates, BLOCK_SIZE, 1)
    apply_candidate_mask_strided(got, None, row_ke, candidates, BLOCK_SIZE, 1)
    assert (got == 1e30).any(), "the tail was sanitized; nothing is being tested"

    selector = get_indexer_topk(backend)
    try:
        selector.resolve_backend(got, top_k, got.shape[0])
    except RuntimeError as e:
        pytest.skip(str(e))
    selected = []
    for x in (ref, got):
        indices = torch.full((len(ends), top_k), -1, device="cuda", dtype=torch.int32)
        selector(x, row_ke, 1, indices, top_k, max(ends))
        selected.append(indices)
    for row, end in enumerate(ends):
        finite = ref[row].isfinite()
        want = {i for i in selected[0][row].tolist() if 0 <= i < end and finite[i]}
        have = {i for i in selected[1][row].tolist() if i >= 0}
        assert all(i < end for i in have), f"row {row} selected past end {end}"
        assert want <= have, f"row {row} (end {end}) lost {sorted(want - have)[:8]}"
