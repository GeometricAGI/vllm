# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernel-level tests for DSpark drafts extended from a request's own history."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_cuda():
    pytest.skip("requires CUDA", allow_module_level=True)

from vllm.v1.worker.gpu.spec_decode.dspark.suffix_extension import (  # noqa: E402
    DSparkSuffixSpeculator,
)

DEVICE = torch.device("cuda")
BLOCK = 3
K = 8
VOCAB = 50
MAX_REQS = 4
MAX_LEN = 200
DSPARK_DRAFT = [41, 42, 43]
DSPARK_CONF = [0.8, 0.7, 0.6]


def _make(min_match: int, confidence: float = 0.9, with_logits: bool = True):
    """A speculator holding only what `extend_drafts` reads, with DSpark's block
    already written to every row's first BLOCK columns."""
    spec = DSparkSuffixSpeculator.__new__(DSparkSuffixSpeculator)
    spec.num_speculative_steps = BLOCK
    spec.num_output_steps = K
    spec.min_match = min_match
    spec.confidence = confidence
    spec.max_depth = max(min_match, 24)
    spec.scan_block = 128
    spec.num_scan_blocks = (MAX_LEN + 127) // 128
    spec.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=MAX_LEN)
    )
    spec.scratch = torch.zeros(
        MAX_REQS, spec.num_scan_blocks, dtype=torch.int64, device=DEVICE
    )
    spec.one_hot = torch.zeros(MAX_REQS, K, dtype=torch.int8, device=DEVICE)
    spec.draft_tokens = torch.zeros(MAX_REQS, K, dtype=torch.int64, device=DEVICE)
    spec.draft_tokens[:, :BLOCK] = torch.tensor(DSPARK_DRAFT)
    spec.draft_token_confidence_probs = torch.zeros(
        MAX_REQS, K, dtype=torch.float32, device=DEVICE
    )
    spec.draft_token_confidence_probs[:, :BLOCK] = torch.tensor(DSPARK_CONF)
    spec.draft_logits = (
        SimpleNamespace(
            values=torch.full(
                (MAX_REQS, K, VOCAB), 7.0, dtype=torch.bfloat16, device=DEVICE
            ),
            row_mapping=None,
        )
        if with_logits
        else None
    )
    spec.req_states = SimpleNamespace(
        all_token_ids=SimpleNamespace(
            gpu=torch.zeros(MAX_REQS, MAX_LEN, dtype=torch.int32, device=DEVICE)
        ),
        total_len=SimpleNamespace(
            gpu=torch.zeros(MAX_REQS, dtype=torch.int32, device=DEVICE)
        ),
    )
    return spec


def _set_history(spec, slot: int, tokens: list[int]) -> None:
    spec.req_states.all_token_ids.gpu[slot, : len(tokens)] = torch.tensor(tokens)
    spec.req_states.total_len.gpu[slot] = len(tokens)


def _set_block(spec, row: int, block: list[int]) -> None:
    spec.draft_tokens[row, :BLOCK] = torch.tensor(block)


def _extend(spec, slots: list[int], num_sampled: list[int] | None = None):
    n = len(slots)
    spec.extend_drafts(
        n,
        torch.tensor(slots, dtype=torch.int32, device=DEVICE),
        torch.tensor(num_sampled or [1] * n, dtype=torch.int32, device=DEVICE),
    )
    return (
        spec.draft_tokens[:n].tolist(),
        spec.draft_token_confidence_probs[:n].tolist(),
    )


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
        spec = _make(min_match=8)
        _set_history(spec, 0, _REPEAT)
        _set_block(spec, 0, _COPY[:BLOCK])
        tokens, conf = _extend(spec, [0])
        assert tokens[0] == _COPY
        assert conf[0] == pytest.approx(DSPARK_CONF + [0.9] * (K - BLOCK))

    def test_block_the_copy_does_not_reproduce_is_not_extended(self):
        spec = _make(min_match=8)
        _set_history(spec, 0, _REPEAT)
        _set_block(spec, 0, [_COPY[0], _COPY[1], 99])
        tokens, conf = _extend(spec, [0])
        assert tokens[0] == _unextended([_COPY[0], _COPY[1], 99])
        assert conf[0] == pytest.approx(_UNEXTENDED_CONF)

    def test_short_match_is_not_extended(self):
        spec = _make(min_match=11)
        _set_history(spec, 0, _REPEAT)
        _set_block(spec, 0, _COPY[:BLOCK])
        tokens, conf = _extend(spec, [0])
        assert tokens[0] == _unextended(_COPY[:BLOCK])
        assert conf[0] == pytest.approx(_UNEXTENDED_CONF)

    def test_copy_no_longer_than_the_block_is_not_extended(self):
        # Only the 2 tokens after the earlier "1 2" are there to copy.
        spec = _make(min_match=2)
        _set_history(spec, 0, [1, 2, 1, 2])
        tokens, _ = _extend(spec, [0])
        assert tokens[0] == _unextended(DSPARK_DRAFT)

    def test_copy_shorter_than_k_ends_in_zero_confidence_filler(self):
        spec = _make(min_match=4)
        history = [9, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4]
        _set_history(spec, 0, history)
        copied = history[5:]  # What followed the earlier 1 2 3 4: 7 tokens.
        _set_block(spec, 0, copied[:BLOCK])
        tokens, conf = _extend(spec, [0])
        assert tokens[0] == copied + [copied[BLOCK - 1]]
        assert conf[0] == pytest.approx(
            DSPARK_CONF + [0.9] * (len(copied) - BLOCK) + [0.0]
        )

    def test_prefill_chunk_is_not_extended(self):
        spec = _make(min_match=8)
        _set_history(spec, 0, _REPEAT)
        _set_block(spec, 0, _COPY[:BLOCK])
        tokens, _ = _extend(spec, [0], num_sampled=[0])
        assert tokens[0] == _unextended(_COPY[:BLOCK])

    def test_requests_only_match_their_own_history(self):
        spec = _make(min_match=8)
        _set_history(spec, 2, _REPEAT)
        _set_history(spec, 1, _SPAN[:10])  # Its suffix recurs only in slot 2.
        _set_block(spec, 0, _COPY[:BLOCK])
        _set_block(spec, 1, _COPY[:BLOCK])
        tokens, _ = _extend(spec, [2, 1])
        assert tokens[0] == _COPY
        assert tokens[1] == _unextended(_COPY[:BLOCK])

    def test_one_hot_logits_on_every_slot_after_the_block(self):
        spec = _make(min_match=8)
        _set_history(spec, 0, _SPAN)  # No match: not extended.
        _set_history(spec, 3, _REPEAT)  # Extended.
        _set_block(spec, 1, _COPY[:BLOCK])
        tokens, _ = _extend(spec, [0, 3])
        values = spec.draft_logits.values.float()
        for row, slot in ((0, 0), (1, 3)):
            assert torch.all(values[slot, :BLOCK] == 7.0)
            for k in range(BLOCK, K):
                logits = values[slot, k]
                assert logits[tokens[row][k]] == 0.0
                assert torch.isinf(logits).sum() == VOCAB - 1

    def test_without_draft_logits(self):
        spec = _make(min_match=8, with_logits=False)
        _set_history(spec, 0, _REPEAT)
        _set_block(spec, 0, _COPY[:BLOCK])
        tokens, _ = _extend(spec, [0])
        assert tokens[0] == _COPY
