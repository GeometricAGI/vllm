# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernel-level tests for DSpark drafts extended from a request's own history."""

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_cuda():
    pytest.skip("requires CUDA", allow_module_level=True)

from vllm.triton_utils import triton  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.dspark.suffix_extension import (  # noqa: E402
    _SCAN_PROGRAMS,
    _strided_scan_kernel,
    extend_dspark_drafts,
    init_one_hot_rows,
)
from vllm.v1.worker.gpu.spec_decode.suffix.speculator import (  # noqa: E402
    _suffix_local_scan_kernel,
)

DEVICE = torch.device("cuda")
BLOCK = 3
K = 8
VOCAB = 50
MAX_REQS = 4
MAX_LEN = 200
SCAN_BLOCK = 128
DSPARK_DRAFT = [41, 42, 43]
DSPARK_CONF = [0.8, 0.7, 0.6]


class Batch:
    """Request histories, and drafts with DSpark's block already in the first
    BLOCK columns of every row."""

    def __init__(
        self, with_logits: bool = True, max_len: int = MAX_LEN, track_one_hot=True
    ):
        self.max_len = max_len
        self.token_ids = torch.zeros(
            MAX_REQS, max_len, dtype=torch.int32, device=DEVICE
        )
        self.total_len = torch.zeros(MAX_REQS, dtype=torch.int32, device=DEVICE)
        self.draft_tokens = torch.zeros(MAX_REQS, K, dtype=torch.int64, device=DEVICE)
        self.draft_tokens[:, :BLOCK] = torch.tensor(DSPARK_DRAFT)
        self.confidences = torch.zeros(MAX_REQS, K, dtype=torch.float32, device=DEVICE)
        self.confidences[:, :BLOCK] = torch.tensor(DSPARK_CONF)
        self.draft_logits = (
            torch.full((MAX_REQS, K, VOCAB), 7.0, dtype=torch.bfloat16, device=DEVICE)
            if with_logits
            else None
        )
        self.one_hot_tokens = (
            init_one_hot_rows(self.draft_logits, BLOCK)
            if self.draft_logits is not None and track_one_hot
            else None
        )
        self.scratch = torch.zeros(
            MAX_REQS, _SCAN_PROGRAMS, dtype=torch.int64, device=DEVICE
        )

    def set_history(self, slot: int, tokens: list[int]) -> None:
        self.token_ids[slot, : len(tokens)] = torch.tensor(tokens)
        self.total_len[slot] = len(tokens)

    def set_block(self, row: int, block: list[int]) -> None:
        self.draft_tokens[row, :BLOCK] = torch.tensor(block)

    def extend(
        self,
        slots: list[int],
        min_match: int,
        num_sampled: list[int] | None = None,
        confidence: float = 0.9,
    ) -> tuple[list[list[int]], list[list[float]]]:
        """Extend rows 0..len(slots)-1; a slot of -1 marks a padding row."""
        n = len(slots)
        self.launch(
            torch.tensor(slots, dtype=torch.int32, device=DEVICE),
            torch.tensor(num_sampled or [1] * n, dtype=torch.int32, device=DEVICE),
            n,
            1,
            min_match,
            confidence,
        )
        return self.draft_tokens[:n].tolist(), self.confidences[:n].tolist()

    def launch(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor,
        num_reqs: int,
        idx_mapping_stride: int,
        min_match: int,
        confidence: float = 0.9,
    ) -> None:
        extend_dspark_drafts(
            self.token_ids,
            self.total_len,
            idx_mapping,
            num_sampled,
            self.draft_tokens,
            self.confidences,
            self.draft_logits,
            self.one_hot_tokens,
            self.scratch,
            num_reqs=num_reqs,
            idx_mapping_stride=idx_mapping_stride,
            block_size=BLOCK,
            min_match=min_match,
            confidence=confidence,
            max_depth=max(min_match, 24),
            scan_block=SCAN_BLOCK,
            max_model_len=self.max_len,
        )


def _assert_one_hot(batch: Batch, slot: int, tokens: list[int]) -> None:
    """DSpark's block rows untouched, and each row after it exactly one-hot."""
    assert batch.draft_logits is not None
    values = batch.draft_logits[slot].float()
    assert torch.all(values[:BLOCK] == 7.0)
    for k in range(BLOCK, K):
        assert values[k, tokens[k]] == 0.0
        assert torch.isinf(values[k]).sum() == VOCAB - 1


# 20 distinct tokens, then the first 10 again: the suffix of length 10 recurs,
# and what followed it (tokens 11..) is the copy.
_SPAN = list(range(1, 21))
_REPEAT = _SPAN + _SPAN[:10]
_COPY = _SPAN[10 : 10 + K]
_UNEXTENDED_CONF = DSPARK_CONF + [0.0] * (K - BLOCK)


def _unextended(block: list[int]) -> list[int]:
    return block + [block[-1]] * (K - BLOCK)


class TestExtendDrafts:
    def test_long_match_reproducing_the_block_extends_it(self):
        batch = Batch()
        batch.set_history(0, _REPEAT)
        batch.set_block(0, _COPY[:BLOCK])
        tokens, conf = batch.extend([0], min_match=8)
        assert tokens[0] == _COPY
        assert conf[0] == pytest.approx(DSPARK_CONF + [0.9] * (K - BLOCK))

    def test_block_the_copy_does_not_reproduce_is_not_extended(self):
        batch = Batch()
        batch.set_history(0, _REPEAT)
        batch.set_block(0, [_COPY[0], _COPY[1], 99])
        tokens, conf = batch.extend([0], min_match=8)
        assert tokens[0] == _unextended([_COPY[0], _COPY[1], 99])
        assert conf[0] == pytest.approx(_UNEXTENDED_CONF)

    def test_short_match_is_not_extended(self):
        batch = Batch()
        batch.set_history(0, _REPEAT)
        batch.set_block(0, _COPY[:BLOCK])
        tokens, conf = batch.extend([0], min_match=11)
        assert tokens[0] == _unextended(_COPY[:BLOCK])
        assert conf[0] == pytest.approx(_UNEXTENDED_CONF)

    def test_copy_no_longer_than_the_block_is_not_extended(self):
        # Only the 2 tokens after the earlier "1 2" are there to copy.
        batch = Batch()
        batch.set_history(0, [1, 2, 1, 2])
        tokens, _ = batch.extend([0], min_match=2)
        assert tokens[0] == _unextended(DSPARK_DRAFT)

    def test_copy_shorter_than_k_ends_in_zero_confidence_filler(self):
        batch = Batch()
        history = [9, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4]
        batch.set_history(0, history)
        copied = history[5:]  # What followed the earlier 1 2 3 4: 7 tokens.
        batch.set_block(0, copied[:BLOCK])
        tokens, conf = batch.extend([0], min_match=4)
        assert tokens[0] == copied + [copied[BLOCK - 1]]
        assert conf[0] == pytest.approx(
            DSPARK_CONF + [0.9] * (len(copied) - BLOCK) + [0.0]
        )

    def test_prefill_chunk_is_not_extended(self):
        batch = Batch()
        batch.set_history(0, _REPEAT)
        batch.set_block(0, _COPY[:BLOCK])
        tokens, _ = batch.extend([0], min_match=8, num_sampled=[0])
        assert tokens[0] == _unextended(_COPY[:BLOCK])

    def test_requests_only_match_their_own_history(self):
        batch = Batch()
        batch.set_history(2, _REPEAT)
        batch.set_history(1, _SPAN[:10])  # Its suffix recurs only in slot 2.
        batch.set_block(0, _COPY[:BLOCK])
        batch.set_block(1, _COPY[:BLOCK])
        tokens, _ = batch.extend([2, 1], min_match=8)
        assert tokens[0] == _COPY
        assert tokens[1] == _unextended(_COPY[:BLOCK])

    @pytest.mark.parametrize("track_one_hot", [True, False])
    def test_one_hot_logits_on_every_slot_after_the_block(self, track_one_hot):
        batch = Batch(track_one_hot=track_one_hot)
        batch.set_history(0, _SPAN)  # No match: not extended.
        batch.set_history(3, _REPEAT)  # Extended.
        batch.set_block(1, _COPY[:BLOCK])
        tokens, _ = batch.extend([0, 3], min_match=8)
        for row, slot in ((0, 0), (1, 3)):
            _assert_one_hot(batch, slot, tokens[row])

    @pytest.mark.parametrize("track_one_hot", [True, False])
    def test_one_hot_logits_stay_one_hot_across_steps(self, track_one_hot):
        # Rows change tokens, keep them, and pass to another history.
        batch = Batch(track_one_hot=track_one_hot)
        steps = [
            ([0, 3], {0: _REPEAT, 3: _SPAN}, [_COPY[:BLOCK], DSPARK_DRAFT]),
            ([0, 3], {0: _REPEAT, 3: _REPEAT}, [_COPY[:BLOCK], _COPY[:BLOCK]]),
            ([3, 0], {0: _SPAN, 3: _REPEAT}, [_COPY[:BLOCK], [1, 2, 3]]),
            ([0], {0: [5, 6, 7, 8] * 5}, [[5, 6, 7]]),
            ([1, 0], {1: _REPEAT, 0: [5, 6, 7, 8] * 5}, [_COPY[:BLOCK], [5, 6, 7]]),
        ]
        for slots, histories, blocks in steps:
            for slot, history in histories.items():
                batch.set_history(slot, history)
            for row, block in enumerate(blocks):
                batch.set_block(row, block)
            tokens, _ = batch.extend(slots, min_match=4)
            for row, slot in enumerate(slots):
                _assert_one_hot(batch, slot, tokens[row])

    @pytest.mark.parametrize("track_one_hot", [True, False])
    def test_padding_rows_are_left_alone(self, track_one_hot):
        # The layout of DSpark's sample_idx_mapping: row b's request at b * 3,
        # -1 for a CUDA graph's padding rows.
        batch = Batch(track_one_hot=track_one_hot)
        batch.set_history(1, _REPEAT)
        batch.set_history(2, _REPEAT)
        for row in range(3):
            batch.set_block(row, _COPY[:BLOCK])
        batch.draft_tokens[0, BLOCK:] = -5
        batch.draft_tokens[2, BLOCK:] = -5
        assert batch.draft_logits is not None
        logits_before = batch.draft_logits.clone()
        idx_mapping = torch.full((9,), 7, dtype=torch.int64, device=DEVICE)
        idx_mapping[0::3] = torch.tensor([-1, 1, -1])
        batch.launch(
            idx_mapping,
            torch.ones(3, dtype=torch.int32, device=DEVICE),
            num_reqs=3,
            idx_mapping_stride=3,
            min_match=8,
        )
        tokens = batch.draft_tokens.tolist()
        assert tokens[1] == _COPY
        assert tokens[0][BLOCK:] == tokens[2][BLOCK:] == [-5] * (K - BLOCK)
        # Only slot 1's logits changed; slot 2 had a history but no row.
        changed = (batch.draft_logits != logits_before).flatten(1).any(dim=1)
        assert changed.tolist() == [False, True, False, False]
        _assert_one_hot(batch, 1, tokens[1])

    def test_cuda_graph_replay_with_padding_rows(self):
        # Captured at 4 rows with every row padding, replayed with 2 real ones:
        # the same drafts and logits as an eager launch.
        eager, graphed = Batch(), Batch()
        for batch in (eager, graphed):
            batch.set_history(0, _REPEAT)
            batch.set_history(3, [5, 6, 7, 8] * 5)
            batch.set_block(0, [5, 6, 7])
            batch.set_block(1, _COPY[:BLOCK])
        eager.extend([3, 0], min_match=4)

        idx_mapping = torch.full((4,), -1, dtype=torch.int32, device=DEVICE)
        num_sampled = torch.zeros(4, dtype=torch.int32, device=DEVICE)
        graphed.launch(idx_mapping, num_sampled, 4, 1, min_match=4)  # Compile.
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graphed.launch(idx_mapping, num_sampled, 4, 1, min_match=4)
        idx_mapping[:2] = torch.tensor([3, 0])
        num_sampled[:2] = 1
        graph.replay()
        torch.cuda.synchronize()

        assert torch.equal(graphed.draft_tokens[:2], eager.draft_tokens[:2])
        assert torch.equal(graphed.confidences[:2], eager.confidences[:2])
        assert graphed.draft_logits is not None and eager.draft_logits is not None
        assert torch.equal(graphed.draft_logits, eager.draft_logits)

    def test_without_draft_logits(self):
        batch = Batch(with_logits=False)
        batch.set_history(0, _REPEAT)
        batch.set_block(0, _COPY[:BLOCK])
        tokens, _ = batch.extend([0], min_match=8)
        assert tokens[0] == _COPY

    def test_stale_scan_results_are_overwritten(self):
        batch = Batch()
        batch.set_history(0, _REPEAT)
        batch.set_block(0, _COPY[:BLOCK])
        # A stale score everywhere: a 30-token match ending at position 2.
        batch.scratch.fill_(30 * (MAX_LEN + 1) + 2)
        tokens, _ = batch.extend([0], min_match=8)
        assert tokens[0] == _COPY

    def test_match_deep_in_a_long_history(self):
        # 547 scan chunks, spread over every scan program of a lone request.
        filler = torch.randint(100, 1000, (135_000,)).tolist()
        batch = Batch(with_logits=False, max_len=140_000)
        batch.set_history(0, filler + _REPEAT)
        batch.set_block(0, _COPY[:BLOCK])
        tokens, _ = batch.extend([0], min_match=8)
        assert tokens[0] == _COPY


def _reference_scan(history, num_sampled, num_blocks, max_depth, block, lp1):
    """Per chunk of `block` positions: the best match_len * lp1 + pos."""
    seq_len = len(history)
    out = [0] * num_blocks
    for blk in range(num_blocks):
        for pos in range(blk * block, min((blk + 1) * block, seq_len)):
            if pos < 1 or num_sampled == 0:
                continue
            match_len = 0
            for t in range(max_depth):
                src_pos = pos - 1 - t
                if src_pos < 0 or history[src_pos] != history[seq_len - 1 - t]:
                    break
                match_len += 1
            if match_len > 0:
                out[blk] = max(out[blk], match_len * lp1 + pos)
    return out


class TestSuffixScan:
    @pytest.mark.parametrize("max_depth", [1, 4, 16])
    def test_matches_reference_scan(self, max_depth):
        # A 2-3 token alphabet makes deep matches and ties common; lengths
        # include histories shorter than the depth.
        gen = torch.Generator().manual_seed(max_depth)
        block, max_len, num_reqs = 32, 160, 6
        lp1 = max_len + 1
        num_blocks = triton.cdiv(max_len, block)
        for trial in range(20):
            lengths = torch.randint(1, max_len, (num_reqs,), generator=gen).tolist()
            lengths[0] = min(lengths[0], max_depth)
            alphabet = 2 + trial % 2
            histories = [
                torch.randint(0, alphabet, (n,), generator=gen).tolist()
                for n in lengths
            ]
            num_sampled = [0 if i == 1 else 1 for i in range(num_reqs)]
            token_ids = torch.full((num_reqs, max_len), 9, dtype=torch.int32)
            for i, history in enumerate(histories):
                token_ids[i, : len(history)] = torch.tensor(history)
            scratch = torch.full(
                (num_reqs, num_blocks), -7, dtype=torch.int64, device=DEVICE
            )
            _suffix_local_scan_kernel[(num_reqs, num_blocks)](
                token_ids.to(DEVICE),
                max_len,
                torch.arange(num_reqs, dtype=torch.int32, device=DEVICE),
                torch.tensor(lengths, dtype=torch.int32, device=DEVICE),
                torch.tensor(num_sampled, dtype=torch.int32, device=DEVICE),
                scratch,
                num_blocks,
                lp1,
                MAX_DEPTH=max_depth,
                BLOCK=block,
            )
            # The fixed-grid scan DSpark captures: 3 programs per request.
            strided = torch.full((num_reqs, 3), -7, dtype=torch.int64, device=DEVICE)
            _strided_scan_kernel[(num_reqs, 3)](
                token_ids.to(DEVICE),
                max_len,
                torch.arange(num_reqs, dtype=torch.int32, device=DEVICE),
                1,
                torch.tensor(lengths, dtype=torch.int32, device=DEVICE),
                torch.tensor(num_sampled, dtype=torch.int32, device=DEVICE),
                strided,
                3,
                lp1,
                MAX_DEPTH=max_depth,
                BLOCK=block,
            )
            for i, history in enumerate(histories):
                expected = _reference_scan(
                    history, num_sampled[i], num_blocks, max_depth, block, lp1
                )
                assert scratch[i].tolist() == expected, (trial, i, history)
                assert strided[i].max().item() == max(expected), (trial, i)
