# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multi-turn chats whose prompts stay inside one cache block, on a hybrid
model (full attention + Mamba "align" + sliding-window drafter + scratch ring)
with a hash unit finer than the block.

Every turn caches its prompt tail in a fresh block per cacheable group and
leaves the previous turn's tail cached. Sending the turns round-robin over
more chats than in-flight slots makes those superseded tails more recently
used than the tails the next requests need, so the pool evicts them first.
"""

from collections import deque

import pytest
import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, MambaSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

pytestmark = pytest.mark.cpu_test

# The deployment's shape scaled by 8: 128-token unit, 9216-token blocks,
# ~940-token openings, 120-token replies, 8192-token steps.
HASH_UNIT = 16
BLOCK_SIZE = 72 * HASH_UNIT
OPENING_TOKENS = 118
REPLY_TOKENS = 15
USER_TOKENS = 9
STEP_TOKENS = 1024
NUM_SPECULATIVE_BLOCKS = 7
NUM_CACHEABLE_GROUPS = 3
# Full attention, Mamba running state plus speculative states, drafter, ring.
BLOCKS_PER_RUNNING_REQUEST = 1 + (1 + NUM_SPECULATIVE_BLOCKS) + 1 + 1

NUM_CHATS = 60
NUM_TURNS = 4
CONCURRENCY = 8


@pytest.fixture(autouse=True)
def _auto_init_hash_fn():
    init_none_hash(sha256)


def _create_scheduler(num_blocks: int) -> Scheduler:
    vllm_config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=16,
            max_num_batched_tokens=STEP_TOKENS,
            max_model_len=8192,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
            watermark=0.0,
        ),
        model_config=ModelConfig(
            model="facebook/opt-125m",
            trust_remote_code=True,
            dtype="float16",
            seed=42,
            skip_tokenizer_init=True,
        ),
        cache_config=CacheConfig(
            block_size=BLOCK_SIZE,
            enable_prefix_caching=True,
            prefix_match_unit=HASH_UNIT,
        ),
    )
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=BLOCK_SIZE,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=BLOCK_SIZE,
                    shapes=((1, 1),),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(
                    enable_prefix_caching=True,
                    num_speculative_blocks=NUM_SPECULATIVE_BLOCKS,
                ),
            ),
            new_kv_cache_group(
                ["swa_draft"],
                AttentionSpec(
                    block_size=BLOCK_SIZE,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
                SlidingWindowManager.config(sliding_window=4 * HASH_UNIT),
            ),
            new_kv_cache_group(
                ["ring"],
                AttentionSpec(
                    block_size=2,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
                CircularBufferManager.config(),
            ),
        ],
    )
    scheduler = Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=BLOCK_SIZE,
        hash_block_size=HASH_UNIT,
        collect_stats=True,
    )
    assert scheduler.kv_cache_manager.coordinator.enable_partial_hash_hits
    assert scheduler.mamba_partial_cache_hit
    return scheduler


class _Chats:
    """Clients that each send one turn at a time and append the reply."""

    def __init__(self, scheduler: Scheduler):
        self.scheduler = scheduler
        self.block_hasher = get_request_block_hasher(HASH_UNIT, sha256)
        self.histories: dict[int, list[int]] = {}
        # (chat, turn) -> (cached prompt tokens, prompt tokens)
        self.prefill: dict[tuple[int, int], tuple[int, int]] = {}
        self.returned: set[tuple[int, int]] = set()
        self.peak_used_blocks = 0

    def _request(self, chat: int, turn: int) -> Request:
        marker = 1000 * (chat + 1) + 100 * turn
        if turn == 0:
            # Unique from the first token: no prefix is shared across chats.
            self.histories[chat] = [marker + i for i in range(OPENING_TOKENS)]
        else:
            self.histories[chat] += [marker + i for i in range(USER_TOKENS)]
        sampling_params = SamplingParams(max_tokens=REPLY_TOKENS, ignore_eos=True)
        sampling_params.update_from_generation_config({}, eos_token_id=100)
        return Request(
            request_id=f"{chat}-{turn}",
            prompt_token_ids=list(self.histories[chat]),
            sampling_params=sampling_params,
            pooling_params=None,
            block_hasher=self.block_hasher,
        )

    def run(self, jobs: list[tuple[int, int]], concurrency: int = CONCURRENCY) -> None:
        """Send `jobs` in order from `concurrency` workers. A turn is sent only
        after the same chat's previous turn has returned."""
        scheduler = self.scheduler
        pool = scheduler.kv_cache_manager.block_pool
        pending = deque(jobs)
        in_flight: dict[str, tuple[int, int, Request]] = {}
        while pending or in_flight:
            while pending and len(in_flight) < concurrency:
                chat, turn = pending[0]
                if turn > 0 and (chat, turn - 1) not in self.returned:
                    break
                pending.popleft()
                request = self._request(chat, turn)
                in_flight[request.request_id] = (chat, turn, request)
                scheduler.add_request(request)

            output = scheduler.schedule()
            assert output.num_scheduled_tokens, "the pool cannot fit the requests"
            self.peak_used_blocks = max(
                self.peak_used_blocks,
                pool.num_gpu_blocks - 1 - pool.get_num_free_blocks(),
            )
            req_ids = list(output.num_scheduled_tokens)
            sampled_token_ids: list[list[int]] = []
            for req_id in req_ids:
                chat, turn, request = in_flight[req_id]
                if request.prefill_stats is not None and (
                    request.prefill_stats.num_prompt_tokens
                ):
                    self.prefill.setdefault(
                        (chat, turn),
                        (
                            request.prefill_stats.num_cached_tokens,
                            request.num_prompt_tokens,
                        ),
                    )
                prefilled = request.num_computed_tokens >= request.num_tokens
                reply_token = 500_000 + 1000 * chat + 100 * turn
                sampled_token_ids.append(
                    [reply_token + len(request.output_token_ids)] if prefilled else []
                )
            scheduler.update_from_output(
                output,
                ModelRunnerOutput(req_ids=req_ids, sampled_token_ids=sampled_token_ids),
            )
            for req_id in req_ids:
                chat, turn, request = in_flight[req_id]
                if request.is_finished():
                    self.histories[chat] += list(request.output_token_ids)
                    self.returned.add((chat, turn))
                    del in_flight[req_id]

    def hit_map(self) -> str:
        return "\n".join(
            f"turn {turn} "
            + "".join(
                "." if self.prefill[chat, turn][0] else "x" for chat in range(NUM_CHATS)
            )
            for turn in range(1, NUM_TURNS)
        )

    def assert_later_turns_hit(self) -> None:
        missed = []
        for chat in range(NUM_CHATS):
            for turn in range(1, NUM_TURNS):
                cached, _ = self.prefill[chat, turn]
                previous_prompt = self.prefill[chat, turn - 1][1]
                # A resend matches at most its previous prompt less one token.
                expected = (previous_prompt - 1) // HASH_UNIT * HASH_UNIT
                if cached != expected:
                    missed.append((chat, turn, cached, expected))
        assert not missed, (
            f"{len(missed)} of {NUM_CHATS * (NUM_TURNS - 1)} later turns missed "
            f"('x' = no cached tokens, chats in send order):\n{self.hit_map()}"
        )


def _num_cached_blocks(scheduler: Scheduler) -> int:
    pool = scheduler.kv_cache_manager.block_pool
    return sum(block.block_hash is not None for block in pool.blocks)


BACK_TO_BACK = [
    (chat, turn)
    for first in range(0, NUM_CHATS, CONCURRENCY)
    for turn in range(NUM_TURNS)
    for chat in range(first, min(first + CONCURRENCY, NUM_CHATS))
]
INTERLEAVED = [(chat, turn) for turn in range(NUM_TURNS) for chat in range(NUM_CHATS)]

# Every chat's latest tail plus what the in-flight requests hold.
LIVE_BLOCKS = (
    NUM_CHATS * NUM_CACHEABLE_GROUPS + CONCURRENCY * BLOCKS_PER_RUNNING_REQUEST
)


def test_small_turn_takes_a_block_per_group_and_keeps_the_old_tail():
    """A prompt far smaller than a block still takes a whole block in every
    group, and a follow-up turn adds a block per cacheable group while the
    tail it extended stays cached."""
    scheduler = _create_scheduler(num_blocks=64)
    chats = _Chats(scheduler)

    chats.run([(0, 0)], concurrency=1)
    assert chats.peak_used_blocks == BLOCKS_PER_RUNNING_REQUEST
    assert _num_cached_blocks(scheduler) == NUM_CACHEABLE_GROUPS

    chats.run([(0, 1)], concurrency=1)
    assert chats.prefill[0, 1][0] == (OPENING_TOKENS - 1) // HASH_UNIT * HASH_UNIT
    assert chats.peak_used_blocks == BLOCKS_PER_RUNNING_REQUEST
    assert _num_cached_blocks(scheduler) == 2 * NUM_CACHEABLE_GROUPS


def test_back_to_back_turns_hit():
    scheduler = _create_scheduler(num_blocks=300)
    chats = _Chats(scheduler)
    chats.run(BACK_TO_BACK)
    chats.assert_later_turns_hit()


def test_live_tail_outlives_superseded_tail():
    """Under pressure the pool gives up a tail a later turn has extended
    before a tail whose chat has not continued yet."""
    # Room for five tails next to a running request, which takes one more
    # block for a step when it moves its own Mamba tail off the running state.
    num_blocks = 1 + 5 * NUM_CACHEABLE_GROUPS + BLOCKS_PER_RUNNING_REQUEST
    scheduler = _create_scheduler(num_blocks)
    chats = _Chats(scheduler)
    # Chat 0 extends its first tail; chat 1 has not continued yet.
    for job in [(0, 0), (1, 0), (0, 1), (2, 0), (3, 0)]:
        chats.run([job], concurrency=1)
    assert chats.prefill[0, 1][0] > 0
    assert _num_cached_blocks(scheduler) == 5 * NUM_CACHEABLE_GROUPS

    chats.run([(4, 0)], concurrency=1)
    assert _num_cached_blocks(scheduler) == 6 * NUM_CACHEABLE_GROUPS - 1
    chats.run([(1, 1)], concurrency=1)
    assert chats.prefill[1, 1][0] == (OPENING_TOKENS - 1) // HASH_UNIT * HASH_UNIT


@pytest.mark.parametrize(
    "num_blocks",
    [
        # Room for a superseded tail next to every live one.
        pytest.param(500, id="two-tails-per-chat"),
        pytest.param(300, id="one-tail-per-chat"),
    ],
)
def test_interleaved_turns_hit(num_blocks: int):
    """A pool that holds every chat's latest tail serves every later turn."""
    assert num_blocks > LIVE_BLOCKS
    scheduler = _create_scheduler(num_blocks)
    chats = _Chats(scheduler)
    chats.run(INTERLEAVED)
    chats.assert_later_turns_hit()


def test_tail_two_requests_branch_from_keeps_its_place():
    """A tail that a second request resumes from is a shared prefix, not a
    superseded turn, and is evicted in its usual order."""
    scheduler = _create_scheduler(num_blocks=64)
    pool = scheduler.kv_cache_manager.block_pool
    chats = _Chats(scheduler)
    chats.run([(0, 0), (0, 1)], concurrency=1)
    assert len(pool._superseded_free_blocks) == NUM_CACHEABLE_GROUPS

    # Another continuation of the opening.
    branch = list(chats.histories[0][:OPENING_TOKENS]) + [7] * 20
    sampling_params = SamplingParams(max_tokens=1, ignore_eos=True)
    sampling_params.update_from_generation_config({}, eos_token_id=100)
    request = Request(
        request_id="branch",
        prompt_token_ids=branch,
        sampling_params=sampling_params,
        pooling_params=None,
        block_hasher=chats.block_hasher,
    )
    scheduler.add_request(request)
    scheduler.schedule()
    assert request.prefill_stats is not None
    hit_tokens = (OPENING_TOKENS - 1) // HASH_UNIT * HASH_UNIT
    assert request.prefill_stats.num_cached_tokens == hit_tokens
    assert not pool._superseded_block_ids
    assert not pool._superseded_free_blocks


def test_superseded_tail_stays_superseded_when_a_branch_from_it_is_abandoned():
    """A second request that resumes from a superseded tail and leaves before
    it caches a longer one does not make the tail a shared prefix."""
    scheduler = _create_scheduler(num_blocks=64)
    pool = scheduler.kv_cache_manager.block_pool
    chats = _Chats(scheduler)
    chats.run([(0, 0), (0, 1)], concurrency=1)
    superseded = set(pool._superseded_block_ids)
    assert len(superseded) == NUM_CACHEABLE_GROUPS

    # Another continuation of the opening, too long to prefill in one step.
    branch = list(chats.histories[0][:OPENING_TOKENS]) + [
        9_000_000 + i for i in range(STEP_TOKENS + 200)
    ]
    sampling_params = SamplingParams(max_tokens=1, ignore_eos=True)
    sampling_params.update_from_generation_config({}, eos_token_id=100)
    request = Request(
        request_id="branch",
        prompt_token_ids=branch,
        sampling_params=sampling_params,
        pooling_params=None,
        block_hasher=chats.block_hasher,
    )
    scheduler.add_request(request)
    output = scheduler.schedule()
    assert request.num_computed_tokens < len(branch)
    assert not pool._superseded_block_ids
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(req_ids=[request.request_id], sampled_token_ids=[[]]),
    )

    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert pool._superseded_block_ids == superseded
    assert set(pool._superseded_free_blocks) == superseded


def test_tail_is_superseded_when_a_concurrent_branch_from_it_is_abandoned():
    """Of two requests resuming from a tail at once, one caches a longer tail
    and the other leaves before it does: the tail has one continuation."""
    scheduler = _create_scheduler(num_blocks=64)
    pool = scheduler.kv_cache_manager.block_pool
    chats = _Chats(scheduler)
    chats.run([(0, 0)], concurrency=1)

    def send(request_id: str, new_tokens: list[int]) -> Request:
        sampling_params = SamplingParams(max_tokens=1, ignore_eos=True)
        sampling_params.update_from_generation_config({}, eos_token_id=100)
        request = Request(
            request_id=request_id,
            prompt_token_ids=list(chats.histories[0]) + new_tokens,
            sampling_params=sampling_params,
            pooling_params=None,
            block_hasher=chats.block_hasher,
        )
        scheduler.add_request(request)
        return request

    # The next turn, and a continuation too long to prefill in one step.
    next_turn = send("next-turn", [7] * 20)
    abandoned = send("abandoned", [9_000_000 + i for i in range(STEP_TOKENS + 200)])
    output = scheduler.schedule()
    assert next_turn.request_id in output.num_scheduled_tokens
    assert abandoned.request_id in output.num_scheduled_tokens
    assert abandoned.num_computed_tokens < abandoned.num_tokens
    assert sum(pool._tail_extension_counts.values()) == NUM_CACHEABLE_GROUPS
    assert sum(pool._partial_hit_counts.values()) == NUM_CACHEABLE_GROUPS
    assert not pool._superseded_block_ids

    scheduler.finish_requests(abandoned.request_id, RequestStatus.FINISHED_ABORTED)
    assert len(pool._superseded_block_ids) == NUM_CACHEABLE_GROUPS


def test_a_turn_abandoned_mid_prefill_still_supersedes_its_tail_on_retry():
    """A request that leaves before it caches a longer tail gives back its
    count on the tail it resumed from, so its retry is still the one request
    that resumed from it, not a second branch."""
    scheduler = _create_scheduler(num_blocks=64)
    pool = scheduler.kv_cache_manager.block_pool
    chats = _Chats(scheduler)
    chats.run([(0, 0)], concurrency=1)

    # A next turn too long for one step, so it is still prefilling after one.
    prompt = list(chats.histories[0]) + [
        9_000_000 + i for i in range(STEP_TOKENS + 200)
    ]

    def send(request_id: str) -> Request:
        sampling_params = SamplingParams(max_tokens=1, ignore_eos=True)
        sampling_params.update_from_generation_config({}, eos_token_id=100)
        request = Request(
            request_id=request_id,
            prompt_token_ids=list(prompt),
            sampling_params=sampling_params,
            pooling_params=None,
            block_hasher=chats.block_hasher,
        )
        scheduler.add_request(request)
        return request

    first = send("abandoned")
    output = scheduler.schedule()
    assert first.prefill_stats is not None
    assert first.prefill_stats.num_cached_tokens > 0
    assert first.num_computed_tokens < len(prompt)
    assert sum(pool._partial_hit_counts.values()) == NUM_CACHEABLE_GROUPS
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(req_ids=[first.request_id], sampled_token_ids=[[]]),
    )
    scheduler.finish_requests(first.request_id, RequestStatus.FINISHED_ABORTED)
    assert not pool._partial_hit_counts

    retry = send("retry")
    retry_cached = None
    for _ in range(20):
        if retry.is_finished():
            break
        output = scheduler.schedule()
        scheduled = retry.request_id in output.num_scheduled_tokens
        if retry.prefill_stats is not None and retry_cached is None:
            retry_cached = retry.prefill_stats.num_cached_tokens
        prefilled = scheduled and retry.num_computed_tokens >= retry.num_tokens
        scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=[retry.request_id] if scheduled else [],
                sampled_token_ids=[[42] if prefilled else []] if scheduled else [],
            ),
        )
    assert retry.is_finished()
    assert retry_cached
    assert len(pool._superseded_block_ids) == NUM_CACHEABLE_GROUPS


def test_tail_is_superseded_by_a_turn_whose_tail_ends_a_block():
    """A next turn whose reusable prompt boundary is a block boundary caches
    a full block, not a partial tail, and still supersedes the tail it
    resumed from."""
    scheduler = _create_scheduler(num_blocks=64)
    pool = scheduler.kv_cache_manager.block_pool
    chats = _Chats(scheduler)
    chats.run([(0, 0)], concurrency=1)

    history = chats.histories[0]
    prompt = history + [9_000_000 + i for i in range(BLOCK_SIZE + 1 - len(history))]
    sampling_params = SamplingParams(max_tokens=1, ignore_eos=True)
    sampling_params.update_from_generation_config({}, eos_token_id=100)
    request = Request(
        request_id="next-turn",
        prompt_token_ids=prompt,
        sampling_params=sampling_params,
        pooling_params=None,
        block_hasher=chats.block_hasher,
    )
    scheduler.add_request(request)
    cached = None
    for _ in range(20):
        if request.is_finished():
            break
        output = scheduler.schedule()
        scheduled = request.request_id in output.num_scheduled_tokens
        if request.prefill_stats is not None and cached is None:
            cached = request.prefill_stats.num_cached_tokens
        prefilled = scheduled and request.num_computed_tokens >= request.num_tokens
        scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=[request.request_id] if scheduled else [],
                sampled_token_ids=[[42] if prefilled else []] if scheduled else [],
            ),
        )
    assert request.is_finished()
    assert cached
    assert len(pool._superseded_block_ids) == NUM_CACHEABLE_GROUPS
