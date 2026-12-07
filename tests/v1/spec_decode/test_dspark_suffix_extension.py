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
    extend_dspark_drafts,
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

    def __init__(self, with_logits: bool = True, max_len: int = MAX_LEN):
        self.max_len = max_len
        self.token_ids = torch.zeros(
            MAX_REQS, max_len, dtype=torch.int32, device=DEVICE
        )
        self.history_lens = [0] * MAX_REQS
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
        self.scratch = torch.zeros(
            MAX_REQS,
            triton.cdiv(max_len, SCAN_BLOCK),
            dtype=torch.int64,
            device=DEVICE,
        )

    def set_history(self, slot: int, tokens: list[int]) -> None:
        self.token_ids[slot, : len(tokens)] = torch.tensor(tokens)
        self.total_len[slot] = len(tokens)
        self.history_lens[slot] = len(tokens)

    def set_block(self, row: int, block: list[int]) -> None:
        self.draft_tokens[row, :BLOCK] = torch.tensor(block)

    def extend(
        self,
        slots: list[int],
        min_match: int,
        num_sampled: list[int] | None = None,
        confidence: float = 0.9,
    ) -> tuple[list[list[int]], list[list[float]]]:
        n = len(slots)
        extend_dspark_drafts(
            self.token_ids,
            self.total_len,
            torch.tensor(slots, dtype=torch.int32, device=DEVICE),
            torch.tensor(num_sampled or [1] * n, dtype=torch.int32, device=DEVICE),
            self.draft_tokens,
            self.confidences,
            self.draft_logits,
            self.scratch,
            block_size=BLOCK,
            min_match=min_match,
            confidence=confidence,
            max_depth=max(min_match, 24),
            scan_block=SCAN_BLOCK,
            max_model_len=self.max_len,
            max_total_len=max(self.history_lens[slot] for slot in slots),
        )
        return self.draft_tokens[:n].tolist(), self.confidences[:n].tolist()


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

    def test_one_hot_logits_on_every_slot_after_the_block(self):
        batch = Batch()
        batch.set_history(0, _SPAN)  # No match: not extended.
        batch.set_history(3, _REPEAT)  # Extended.
        batch.set_block(1, _COPY[:BLOCK])
        tokens, _ = batch.extend([0, 3], min_match=8)
        assert batch.draft_logits is not None
        values = batch.draft_logits.float()
        for row, slot in ((0, 0), (1, 3)):
            assert torch.all(values[slot, :BLOCK] == 7.0)
            for k in range(BLOCK, K):
                logits = values[slot, k]
                assert logits[tokens[row][k]] == 0.0
                assert torch.isinf(logits).sum() == VOCAB - 1

    def test_without_draft_logits(self):
        batch = Batch(with_logits=False)
        batch.set_history(0, _REPEAT)
        batch.set_block(0, _COPY[:BLOCK])
        tokens, _ = batch.extend([0], min_match=8)
        assert tokens[0] == _COPY

    def test_scan_blocks_past_the_batch_history_are_ignored(self):
        batch = Batch()
        batch.set_history(0, _REPEAT)
        batch.set_block(0, _COPY[:BLOCK])
        # A stale score in the second scan block, which no history here reaches:
        # a 30-token match ending at position 2.
        batch.scratch[0, 1] = 30 * (MAX_LEN + 1) + 2
        tokens, _ = batch.extend([0], min_match=8)
        assert tokens[0] == _COPY

    def test_match_past_the_first_reduction_chunk(self):
        # The earlier occurrence is in scan block 1054, past the 1024 blocks
        # the extend kernel reduces at a time.
        filler = torch.randint(100, 1000, (135_000,)).tolist()
        batch = Batch(with_logits=False, max_len=140_000)
        batch.set_history(0, filler + _REPEAT)
        batch.set_block(0, _COPY[:BLOCK])
        tokens, _ = batch.extend([0], min_match=8)
        assert tokens[0] == _COPY
