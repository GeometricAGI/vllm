# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
import json
import os
import shutil
import socket
import struct
import tempfile
import threading
import time
import tracemalloc
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
from tokenizers import (
    AddedToken,
    Tokenizer,
    models,
    normalizers,
    pre_tokenizers,
    trainers,
)
from transformers import TokenizersBackend

import vllm.tokenizers.prefix_token_cache as prefix_token_cache
from vllm import envs
from vllm.renderers.base import BaseRenderer
from vllm.renderers.deepseek_v4 import DeepseekV41Renderer
from vllm.renderers.hf import HfRenderer
from vllm.renderers.params import TokenizeParams
from vllm.renderers.registry import RENDERER_REGISTRY
from vllm.tokenizers import get_tokenizer
from vllm.tokenizers.deepseek_v41 import get_deepseek_v41_tokenizer
from vllm.tokenizers.deepseek_v41_encoding import (
    ASSISTANT_SP_TOKEN,
    LATEST_REMINDER_SP_TOKEN,
    SYSTEM_SP_TOKEN,
    USER_SP_TOKEN,
    bos_token,
    dsml_token,
    eos_token,
    thinking_end_token,
    thinking_start_token,
)
from vllm.tokenizers.prefix_token_cache import (
    STORE_PATH_ENV,
    PrefixTokenCache,
    PrefixTokenStore,
    RemotePrefixTokenStore,
    boundary_tokens,
    make_prefix_token_cache,
    make_prefix_token_store,
    serve_prefix_token_store,
    splice_mismatch,
    start_shared_prefix_token_store,
    unsafe_reason,
)

V41_TURN_TOKENS = (
    SYSTEM_SP_TOKEN,
    USER_SP_TOKEN,
    ASSISTANT_SP_TOKEN,
    LATEST_REMINDER_SP_TOKEN,
    thinking_start_token,
    thinking_end_token,
    eos_token,
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
            },
        },
    }
]


def _session(
    tools: bool,
    task: str = "Fix the bug in main.py 123",
    arguments=json.dumps,
):
    """Each request of an agent session, which resends its whole history."""
    messages: list[dict] = [
        {"role": "system", "content": "You are a coding agent.\n"},
        {"role": "user", "content": task},
    ]
    yield list(messages)
    for turn in range(6):
        call = {
            "id": f"call_{turn}",
            "type": "function",
            "function": {
                "name": "read_file",
                "arguments": arguments({"path": f"src/{turn}.py"}),
            },
        }
        messages.append(
            {
                "role": "assistant",
                "reasoning_content": f"I should read file {turn}. ",
                "content": None if tools else f"Answer {turn}!",
                "tool_calls": [call] if tools else None,
            }
        )
        if tools:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": f"def f{turn}():\n    return {turn * 7}\n\n",
                }
            )
        if not tools or turn % 3 == 2:
            messages.append({"role": "user", "content": f" next {turn}\n"})
        yield list(messages)


def _render(tokenizer, messages, tools, **kwargs):
    return tokenizer.apply_chat_template(
        messages, tools=TOOLS if tools else None, tokenize=False, **kwargs
    )


@pytest.fixture(scope="module")
def hf_tokenizer():
    """A byte-level BPE tokenizer trained on rendered V4.1 prompts, so its merges
    span the text next to every special token."""
    raw = Tokenizer(models.BPE())
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    plain = TokenizersBackend(tokenizer_object=Tokenizer(models.BPE()))
    corpus = [
        _render(get_deepseek_v41_tokenizer(plain), messages, tools, thinking=thinking)
        for tools in (True, False)
        for thinking in (True, False)
        for messages in _session(tools)
    ]
    raw.train_from_iterator(
        corpus,
        trainers.BpeTrainer(
            vocab_size=400,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    raw.add_special_tokens([bos_token])
    raw.add_tokens([*V41_TURN_TOKENS, dsml_token])
    return TokenizersBackend(tokenizer_object=raw)


def _encode(tokenizer):
    return lambda text: tokenizer(text, add_special_tokens=False)["input_ids"]


def _cache(hf_tokenizer, max_bytes=2**30, store=None):
    backend = hf_tokenizer.backend_tokenizer
    return PrefixTokenCache(
        backend,
        boundary_tokens(backend),
        store if store is not None else PrefixTokenStore(max_bytes, ttl_s=1800),
    )


@pytest.mark.parametrize("thinking", [True, False])
@pytest.mark.parametrize("tools", [True, False], ids=["tools", "no_tools"])
def test_each_turn_matches_a_full_encode(hf_tokenizer, tools, thinking):
    # Without tools, thinking mode drops earlier reasoning once a user speaks,
    # so a turn is not a prefix of the next; the cache reuses less, never wrongly.
    tokenizer = get_deepseek_v41_tokenizer(hf_tokenizer)
    encode = _encode(hf_tokenizer)
    cache = _cache(hf_tokenizer)
    previous: list[int] = []
    for messages in _session(tools):
        text = _render(tokenizer, messages, tools, thinking=thinking)
        reused_before = cache.reused_tokens
        ids = cache.encode(text, encode)
        assert ids == encode(text)
        reused = cache.reused_tokens - reused_before
        if previous and (tools or not thinking):
            assert ids[: len(previous)] == previous
            assert reused == len(previous)
        elif previous:
            assert 0 < reused < len(previous)
        previous = ids


def test_a_resent_prompt_reuses_all_of_it(hf_tokenizer):
    tokenizer = get_deepseek_v41_tokenizer(hf_tokenizer)
    text = _render(tokenizer, list(_session(True))[2], True)
    encode = _encode(hf_tokenizer)
    cache = _cache(hf_tokenizer)
    cache.encode(text, encode)
    assert cache.encode(text, encode) == encode(text)
    assert cache.hits == 1
    assert cache.reused_tokens == len(encode(text))


def _shared_prefix_tokens(cache, text: str, other: str, encode) -> int:
    """Tokens of `text` up to the last boundary it shares with `other`."""
    common = len(os.path.commonprefix([text.encode(), other.encode()]))
    ends = [end for end, _ in cache._boundaries(text.encode()) if end <= common]
    return len(encode(text.encode()[: ends[-1]].decode()))


def test_branching_sessions_keep_their_own_hits(hf_tokenizer):
    # B shares A's system prompt and tools, then asks something else. Each
    # store takes over the other's shared keys, and both must keep hitting.
    tokenizer = get_deepseek_v41_tokenizer(hf_tokenizer)
    encode = _encode(hf_tokenizer)
    cache = _cache(hf_tokenizer)
    a = [_render(tokenizer, m, True) for m in list(_session(True))[:3]]
    b = [_render(tokenizer, m, True) for m in list(_session(True, "Add a CLI"))[:2]]

    def reused(text: str) -> int:
        before = cache.reused_tokens
        assert cache.encode(text, encode) == encode(text)
        return cache.reused_tokens - before

    reused(a[0])
    assert reused(a[1]) == len(encode(a[0]))
    shared = _shared_prefix_tokens(cache, b[0], a[1], encode)
    assert 0 < shared < len(encode(b[0]))
    assert reused(b[0]) == shared
    assert reused(a[2]) == len(encode(a[1]))
    assert reused(b[1]) == len(encode(b[0]))
    assert len(cache.store) == 2


def test_text_after_the_last_boundary_is_not_reused(hf_tokenizer):
    # A prefill that the next turn continues: its ids may merge differently
    # with what follows, so only the ids up to the last boundary are reused,
    # and only those are held.
    tokenizer = get_deepseek_v41_tokenizer(hf_tokenizer)
    first, second = list(_session(True))[:2]
    encode = _encode(hf_tokenizer)
    cache = _cache(hf_tokenizer)
    head = _render(tokenizer, first, True, thinking=True)
    prefilled = head + "I should rea"
    text = _render(tokenizer, second, True, thinking=True)
    assert text.startswith(prefilled)
    assert cache.encode(prefilled, encode) == encode(prefilled)
    without_prefill = _cache(hf_tokenizer)
    without_prefill.encode(head, encode)
    assert cache.store.nbytes == without_prefill.store.nbytes
    assert cache.encode(text, encode) == encode(text)
    assert cache.reused_tokens == len(encode(head))


def test_store_drops_a_prompt_whose_base_went_after_lookup(hf_tokenizer):
    # As when another API server's prompts evict the base between this
    # server's lookup and store.
    tokenizer = get_deepseek_v41_tokenizer(hf_tokenizer)
    first, second, third = (
        _render(tokenizer, m, True) for m in list(_session(True))[:3]
    )
    clock = _Clock()
    store = PrefixTokenStore(2**30, ttl_s=60, clock=clock)
    lookup = store.lookup

    def lookup_then_expire(keys):
        hit = lookup(keys)
        clock.now += 60
        return hit

    store.lookup = lookup_then_expire  # type: ignore[method-assign]
    cache = _cache(hf_tokenizer, store=store)
    encode = _encode(hf_tokenizer)
    cache.encode(first, encode)
    clock.now = 0
    assert cache.encode(second, encode) == encode(second)
    assert cache.hits == 1
    assert len(store) == 0 and store.nbytes == 0
    assert cache.encode(third, encode) == encode(third)
    assert cache.hits == 1


def test_salts_do_not_share_prompts(hf_tokenizer):
    tokenizer = get_deepseek_v41_tokenizer(hf_tokenizer)
    text = _render(tokenizer, list(_session(True))[-1], True)
    cache = _cache(hf_tokenizer)
    cache.encode(text, _encode(hf_tokenizer), salt="a")
    cache.encode(text, _encode(hf_tokenizer), salt="b")
    assert cache.hits == 0
    cache.encode(text, _encode(hf_tokenizer), salt="a")
    assert cache.hits == 1


def test_budget_bounds_memory_and_keeps_results_exact(hf_tokenizer):
    tokenizer = get_deepseek_v41_tokenizer(hf_tokenizer)
    encode = _encode(hf_tokenizer)
    cache = _cache(hf_tokenizer, max_bytes=2048)
    for tools in (True, False):
        for messages in _session(tools):
            text = _render(tokenizer, messages, tools)
            assert cache.encode(text, encode) == encode(text)
            assert cache.store.nbytes <= 2048


def test_superseded_prompts_are_released(hf_tokenizer):
    tokenizer = get_deepseek_v41_tokenizer(hf_tokenizer)
    cache = _cache(hf_tokenizer)
    for messages in _session(True):
        cache.encode(_render(tokenizer, messages, True), _encode(hf_tokenizer))
    # Each turn extends the last, so only the latest is held.
    assert len(cache.store) == 1


def test_max_length(hf_tokenizer):
    tokenizer = get_deepseek_v41_tokenizer(hf_tokenizer)
    first, second = list(_session(True))[:2]
    cache = _cache(hf_tokenizer)
    encode = _encode(hf_tokenizer)
    n = len(encode(_render(tokenizer, first, True)))
    # A result that reaches max_length may be truncated, so it is not cached.
    cache.encode(_render(tokenizer, first, True), encode, max_length=n)
    assert not len(cache.store)
    cache.encode(_render(tokenizer, first, True), encode)
    # A reused prefix that would reach it leaves the full encode to the caller.
    assert cache.encode(_render(tokenizer, second, True), encode, max_length=n) is None


def _tokenizer(*added: AddedToken, normalizer=None, pre_tokenizer=None) -> Tokenizer:
    raw = Tokenizer(models.BPE())
    raw.pre_tokenizer = pre_tokenizer or pre_tokenizers.ByteLevel(
        add_prefix_space=False
    )
    if normalizer is not None:
        raw.normalizer = normalizer
    raw.add_tokens(list(added))
    return raw


@pytest.mark.parametrize(
    ("tokenizer", "reason"),
    [
        (_tokenizer(AddedToken("<u>")), None),
        (
            _tokenizer(AddedToken("<u>"), normalizer=normalizers.Lowercase()),
            "normalizer",
        ),
        # Matched before normalizing, so each side is normalized on its own.
        (
            _tokenizer(
                AddedToken("<u>", normalized=False),
                normalizer=normalizers.Lowercase(),
            ),
            None,
        ),
        (_tokenizer(AddedToken("<u>", rstrip=True)), "strips whitespace"),
        (_tokenizer(AddedToken("<u>"), AddedToken("<u>x")), "overlaps"),
        (_tokenizer(AddedToken("<u>"), AddedToken("a<u")), "overlaps"),
        (_tokenizer(AddedToken("<u>"), AddedToken(">b")), "overlaps"),
        (_tokenizer(AddedToken("<v>")), "not an added token"),
        (
            _tokenizer(
                AddedToken("<u>"),
                pre_tokenizer=pre_tokenizers.Metaspace(prepend_scheme="first"),
            ),
            "first segment",
        ),
        (
            _tokenizer(
                AddedToken("<u>"),
                pre_tokenizer=pre_tokenizers.Sequence(
                    [pre_tokenizers.Metaspace(prepend_scheme="first")]
                ),
            ),
            "first segment",
        ),
        (
            _tokenizer(
                AddedToken("<u>"),
                pre_tokenizer=pre_tokenizers.Metaspace(prepend_scheme="always"),
            ),
            None,
        ),
    ],
)
def test_unsafe_reason(tokenizer, reason):
    found = unsafe_reason(tokenizer, ["<u>"])
    if reason is None:
        assert found is None
    else:
        assert found is not None and reason in found


def test_the_boundary_pattern_finds_what_a_flat_alternation_finds():
    """Factoring shared prefixes changes the time to search, not the matches."""
    import random

    import regex as re

    words = [f"<|placeholder_{i}|>".encode() for i in range(300)]
    words += ["<｜User｜>".encode(), "<｜Assistant｜>".encode(), "｜DSML｜".encode()]
    words += [b"<think>", b"</think>", b"<a.b>", b"<a+b>"]
    flat = re.compile(b"|".join(map(re.escape, words)))
    factored = re.compile(prefix_token_cache._any_of(words))

    rng = random.Random(0)
    filler = ["<", "<|", "<|placeholder_", "｜", "<｜", "</", "<a", "x", " ", "数"]
    for _ in range(50):
        pieces = [
            rng.choice(words).decode() if rng.random() < 0.3 else rng.choice(filler)
            for _ in range(200)
        ]
        data = "".join(pieces).encode()
        assert [m.span() for m in factored.finditer(data)] == [
            m.span() for m in flat.finditer(data)
        ]


def test_the_boundary_pattern_prefers_the_longer_of_two_words():
    import regex as re

    pattern = re.compile(prefix_token_cache._any_of([b"<a>", b"<a>b", b"<c>"]))
    assert [m[0] for m in pattern.finditer(b"<a>b <a> <c><a>c")] == [
        b"<a>b",
        b"<a>",
        b"<c>",
        b"<a>",
    ]


def test_the_boundary_pattern_takes_a_word_longer_than_the_recursion_limit():
    import sys

    import regex as re

    long_word = b"<" + b"x" * (2 * sys.getrecursionlimit()) + b">"
    pattern = re.compile(prefix_token_cache._any_of([long_word, b"<y>"]))
    assert [m[0] for m in pattern.finditer(b"a<y>" + long_word + b"<x>")] == [
        b"<y>",
        long_word,
    ]


def test_boundaries_too_deeply_nested_to_factor_fall_back_to_a_flat_pattern():
    # Word i shares i bytes with every later word and then leaves them, so the
    # factored pattern nests one group per word: too deep for the parser.
    n = 600
    words = [b"<" + b"a" * i + b"b" + b"c" * (n - i) + b">" for i in range(n)]
    pattern = prefix_token_cache._compile_any_of(words)
    data = b"<aab" + words[5] + b"<a" + words[n - 1] + words[0]
    assert [m[0] for m in pattern.finditer(data)] == [words[5], words[n - 1], words[0]]


def test_boundary_tokens_leave_out_the_unsafe_added_tokens():
    tokenizer = _tokenizer(
        AddedToken("<u>", normalized=False),
        AddedToken("<v>", rstrip=True),
        AddedToken("<w>"),
        AddedToken("a<w"),
        AddedToken("<n>", normalized=True),
        normalizer=normalizers.NFC(),
    )
    assert boundary_tokens(tokenizer) == ["<u>"]


def test_splice_mismatch_catches_an_encode_that_depends_on_position(hf_tokenizer):
    encode = _encode(hf_tokenizer)
    assert splice_mismatch(encode, [USER_SP_TOKEN]) is None
    # As a wrapper that adds a space before the whole text would.
    prefixed = lambda t: encode(" " + t)  # noqa: E731
    assert USER_SP_TOKEN in str(splice_mismatch(prefixed, [USER_SP_TOKEN]))


def _sweepers() -> int:
    return sum(t.name == "prefix-token-store-ttl" for t in threading.enumerate())


def test_a_tokenizer_without_a_fast_backend_gets_no_cache(monkeypatch):
    monkeypatch.delenv(STORE_PATH_ENV, raising=False)
    monkeypatch.setenv("VLLM_PREFIX_TOKEN_CACHE_MB", "1")
    warn = Mock()
    monkeypatch.setattr("vllm.tokenizers.prefix_token_cache.logger.warning", warn)
    sweepers = _sweepers()
    assert make_prefix_token_cache(SimpleNamespace()) is None
    assert "not a fast tokenizer" in warn.call_args.args[0]
    # Nor a store, whose sweeper would run on for nothing.
    assert _sweepers() == sweepers


def test_a_single_word_token_rules_out_boundaries_ending_in_a_word():
    # In the full text "word" follows "t", so it is not matched as a token;
    # in a tail cut after "<b>assistant" it would start the text, and be.
    raw = Tokenizer(models.BPE())
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.train_from_iterator(
        ["hi there assistant word words hello"] * 20,
        trainers.BpeTrainer(
            vocab_size=300,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    raw.add_tokens(
        [
            AddedToken("<b>assistant", normalized=False),
            AddedToken("<c>", normalized=False),
            AddedToken("word", single_word=True, normalized=False),
        ]
    )
    assert boundary_tokens(raw) == ["<c>"]
    assert "single-word" in str(unsafe_reason(raw, ["<b>assistant"]))
    encode = lambda t: raw.encode(t).ids  # noqa: E731
    cache = PrefixTokenCache(raw, ["<c>"], PrefixTokenStore(2**20, ttl_s=1800))
    for text in ("hi<c><b>assistant", "hi<c><b>assistantword"):
        assert cache.encode(text, encode) == encode(text)
    assert cache.hits == 1


def test_a_wrapper_that_encodes_by_position_gets_no_cache(hf_tokenizer, monkeypatch):
    # Its backend passes unsafe_reason; only encoding through it shows that
    # it adds a space before the whole text.
    class Prefixing:
        backend_tokenizer = hf_tokenizer.backend_tokenizer

        def __call__(self, text, **kwargs):
            return hf_tokenizer(" " + text, **kwargs)

    monkeypatch.delenv(STORE_PATH_ENV, raising=False)
    monkeypatch.setenv("VLLM_PREFIX_TOKEN_CACHE_MB", "1")
    warn = Mock()
    monkeypatch.setattr("vllm.tokenizers.prefix_token_cache.logger.warning", warn)
    assert make_prefix_token_cache(hf_tokenizer) is not None
    assert make_prefix_token_cache(Prefixing()) is None
    assert "encodes differently alone" in warn.call_args.args[1]


def test_unsafe_reason_refuses_special_tokens_split_as_text():
    tokenizer = _tokenizer(AddedToken("<u>"))
    tokenizer.encode_special_tokens = True
    assert "splits special tokens" in str(unsafe_reason(tokenizer, ["<u>"]))


def _renderer(hf_tokenizer, cache: PrefixTokenCache | None) -> DeepseekV41Renderer:
    cls = RENDERER_REGISTRY.load_renderer_cls("deepseek_v41")
    renderer = cast(DeepseekV41Renderer, cls.__new__(cls))
    renderer.model_config = SimpleNamespace(multimodal_config=None)
    renderer.tokenizer = get_deepseek_v41_tokenizer(hf_tokenizer)
    renderer._prefix_token_cache = cache
    return renderer


@pytest.mark.parametrize("add_special_tokens", [False, True])
def test_renderer_tokenizes_as_without_the_cache(hf_tokenizer, add_special_tokens):
    cache = _cache(hf_tokenizer)
    plain = _renderer(hf_tokenizer, None)
    cached = _renderer(hf_tokenizer, cache)
    params = TokenizeParams(
        max_total_tokens=100_000, add_special_tokens=add_special_tokens
    )
    for messages in _session(True):
        text = _render(plain.tokenizer, messages, True)
        prompt = {"prompt": text, "cache_salt": "s"}
        want = plain._tokenize_prompt(dict(prompt), params)
        assert cached._tokenize_prompt(dict(prompt), params) == want
        assert want["cache_salt"] == "s"
    assert cache.lookups == (0 if add_special_tokens else 7)


def _constructed_renderer(tokenizer) -> DeepseekV41Renderer:
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            renderer_num_workers=1,
            supports_multimodal_inputs=False,
            multimodal_config=None,
        ),
        parallel_config=SimpleNamespace(_api_process_rank=0),
    )
    return DeepseekV41Renderer(config, tokenizer)  # type: ignore[arg-type]


def test_renderer_caches_only_for_a_safe_tokenizer(hf_tokenizer, monkeypatch):
    monkeypatch.delenv(STORE_PATH_ENV, raising=False)
    monkeypatch.setenv("VLLM_PREFIX_TOKEN_CACHE_MB", "1")
    warn = Mock()
    monkeypatch.setattr("vllm.tokenizers.prefix_token_cache.logger.warning", warn)
    safe = _constructed_renderer(get_deepseek_v41_tokenizer(hf_tokenizer))
    assert isinstance(safe._prefix_token_cache, PrefixTokenCache)
    warn.assert_not_called()

    raw = Tokenizer.from_str(hf_tokenizer.backend_tokenizer.to_str())
    raw.pre_tokenizer = pre_tokenizers.Metaspace(prepend_scheme="first")
    first_only = TokenizersBackend(tokenizer_object=raw)
    unsafe = _constructed_renderer(get_deepseek_v41_tokenizer(first_only))
    assert unsafe._prefix_token_cache is None
    assert "first segment" in warn.call_args.args[1]


def test_renderer_falls_back_when_reuse_would_truncate(hf_tokenizer):
    cache = _cache(hf_tokenizer)
    plain = _renderer(hf_tokenizer, None)
    cached = _renderer(hf_tokenizer, cache)
    first, second = (
        _render(plain.tokenizer, m, True) for m in list(_session(True))[:2]
    )
    n = len(_encode(hf_tokenizer)(first))
    params = TokenizeParams(
        max_total_tokens=n, max_output_tokens=0, add_special_tokens=False
    )
    for text in (first, second):
        want = plain._tokenize_prompt({"prompt": text}, params)
        assert cached._tokenize_prompt({"prompt": text}, params) == want
    # The second turn hit the first, but reached max_length (n + 1) with it,
    # so the plain encode truncated it instead.
    assert len(want["prompt_token_ids"]) == n + 1
    assert cache.store.hits == 1


def test_text_prompts_carry_the_salt_before_tokenization():
    prompts = [{"prompt": "a"}, {"prompt_token_ids": [1]}]
    salted = BaseRenderer._salt_text_prompts(prompts, {"cache_salt": "s"})
    assert salted == [{"prompt": "a", "cache_salt": "s"}, {"prompt_token_ids": [1]}]
    assert prompts[0] == {"prompt": "a"}
    assert BaseRenderer._salt_text_prompts(prompts, None) == prompts


class _Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


def _wait_for(condition, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def test_a_process_store_drops_idle_prompts_without_traffic(monkeypatch):
    monkeypatch.delenv(STORE_PATH_ENV, raising=False)
    monkeypatch.setenv("VLLM_PREFIX_TOKEN_CACHE_MB", "1")
    monkeypatch.setenv("VLLM_PREFIX_TOKEN_CACHE_TTL_S", "1")
    monkeypatch.setattr(prefix_token_cache, "_SWEEP_MIN_S", 0.05)
    store = make_prefix_token_store()
    assert isinstance(store, PrefixTokenStore)
    store.store([b"k" * 32], None, [1], b"\x01\x00\x00\x00")
    assert len(store) == 1
    _wait_for(lambda: len(store) == 0)


def test_store_ignores_a_base_past_its_own_keys():
    # As a peer could send: the base entry has 4 boundaries, the prompt 1.
    store = PrefixTokenStore(2**20, ttl_s=1800)
    keys = [bytes([i]) * 32 for i in range(4)]
    store.store(keys, None, [1, 2, 3, 4], bytes(range(16)))
    hit = store.lookup(keys)
    assert hit is not None and hit[1] == 3
    store.store(keys[:1], (hit[0], hit[1]), [], b"")
    assert len(store) == 1


def test_the_budget_counts_all_of_a_boundary(monkeypatch):
    # A prompt with a boundary after every token costs the most per id.
    n = 20_000
    tracemalloc.start()
    try:
        store = PrefixTokenStore(2**34, ttl_s=1800)
        before = tracemalloc.get_traced_memory()[0]
        keys = [hashlib.sha256(str(i).encode()).digest() for i in range(n)]
        store.store(keys, None, list(range(1, n + 1)), bytes(4 * n))
        del keys
        held = tracemalloc.get_traced_memory()[0] - before
    finally:
        tracemalloc.stop()
    assert held <= store.nbytes


def test_ttl_zero_keeps_prompts_until_the_budget(monkeypatch):
    monkeypatch.delenv(STORE_PATH_ENV, raising=False)
    monkeypatch.setenv("VLLM_PREFIX_TOKEN_CACHE_MB", "1")
    monkeypatch.setenv("VLLM_PREFIX_TOKEN_CACHE_TTL_S", "0")
    store = make_prefix_token_store()
    assert isinstance(store, PrefixTokenStore)
    store.store([b"k" * 32], None, [1], b"\x01\x00\x00\x00")
    store.expire()
    assert len(store) == 1


def test_idle_prompts_expire_whatever_the_budget(hf_tokenizer):
    tokenizer = get_deepseek_v41_tokenizer(hf_tokenizer)
    first, second, third = list(_session(True))[:3]
    clock = _Clock()
    store = PrefixTokenStore(2**30, ttl_s=60, clock=clock)
    cache = _cache(hf_tokenizer, store=store)
    encode = _encode(hf_tokenizer)
    cache.encode(_render(tokenizer, first, True), encode)
    clock.now = 59
    cache.encode(_render(tokenizer, second, True), encode)
    assert cache.hits == 1
    clock.now = 59 + 60
    store.expire()
    assert len(store) == 0 and store.nbytes == 0
    text = _render(tokenizer, third, True)
    assert cache.encode(text, encode) == encode(text)
    assert cache.hits == 1


@pytest.fixture
def socket_dir():
    # A short path: macOS caps a Unix socket's path at 104 bytes.
    path = tempfile.mkdtemp(dir="/tmp")
    yield path
    shutil.rmtree(path, ignore_errors=True)


def test_api_servers_share_one_store(hf_tokenizer, socket_dir):
    path = os.path.join(socket_dir, "s")
    store = PrefixTokenStore(2**30, ttl_s=1800)
    server = serve_prefix_token_store(path, store)
    tokenizer = get_deepseek_v41_tokenizer(hf_tokenizer)
    encode = _encode(hf_tokenizer)
    # Two API servers; each turn goes to the other one.
    caches = [_cache(hf_tokenizer, store=RemotePrefixTokenStore(path)) for _ in "ab"]
    previous = 0
    for turn, messages in enumerate(_session(True)):
        cache = caches[turn % 2]
        text = _render(tokenizer, messages, True, thinking=True)
        reused_before = cache.reused_tokens
        held_before = store.nbytes
        assert cache.encode(text, encode, salt="k") == encode(text)
        assert cache.reused_tokens - reused_before == previous
        previous = len(encode(text))
        # Stores are not acknowledged, and the next turn looks up over the
        # other connection, so it could otherwise arrive first.
        _wait_for(lambda held=held_before: store.nbytes != held)
    assert store.hits == 6 and len(store) == 1
    server.shutdown()
    server.server_close()


def test_unreachable_store_tokenizes_in_full(hf_tokenizer, socket_dir):
    tokenizer = get_deepseek_v41_tokenizer(hf_tokenizer)
    encode = _encode(hf_tokenizer)
    text = _render(tokenizer, list(_session(True))[1], True)
    # No store at the path, as before the launcher starts it.
    missing = _cache(hf_tokenizer, store=RemotePrefixTokenStore(socket_dir + "/x"))
    assert missing.encode(text, encode) == encode(text)
    # A store that closes the connection, as when its process dies.
    path = os.path.join(socket_dir, "s")
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(path)
        listener.listen()
        cache = _cache(hf_tokenizer, store=RemotePrefixTokenStore(path))
        cache.store._connection()  # type: ignore[union-attr]
        listener.accept()[0].close()
        assert cache.encode(text, encode) == encode(text)
    assert cache.hits == 0 and missing.hits == 0


def test_each_store_outage_is_logged(monkeypatch, socket_dir):
    warn, info = Mock(), Mock()
    monkeypatch.setattr("vllm.tokenizers.prefix_token_cache.logger.warning", warn)
    monkeypatch.setattr("vllm.tokenizers.prefix_token_cache.logger.info", info)
    monkeypatch.setattr(prefix_token_cache, "_RECONNECT_AFTER_S", 0.0)
    path = os.path.join(socket_dir, "s")
    remote = RemotePrefixTokenStore(path)
    keys = [b"k" * 32]
    # Before the launcher serves it: one outage, however many attempts.
    assert remote.lookup(keys) is None
    assert remote.lookup(keys) is None
    assert warn.call_count == 1
    server = serve_prefix_token_store(path, PrefixTokenStore(2**20, ttl_s=1800))
    assert remote.lookup(keys) is None
    assert "reachable again" in info.call_args.args[0]
    server.shutdown()
    server.server_close()
    # A thread opens its own connection, which now fails: a second outage.
    worker = threading.Thread(target=remote.lookup, args=(keys,))
    worker.start()
    worker.join()
    assert warn.call_count == 2


def test_a_reply_too_large_to_be_real_is_refused(monkeypatch, socket_dir):
    warn = Mock()
    monkeypatch.setattr("vllm.tokenizers.prefix_token_cache.logger.warning", warn)
    path = os.path.join(socket_dir, "s")
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(path)
        listener.listen()

        def reply() -> None:
            conn, _ = listener.accept()
            with conn:
                conn.recv(1 + 4 + 32)
                conn.sendall(struct.pack("<qII", 0, 0, 0xFFFFFFFF))
                conn.recv(1)

        server = threading.Thread(target=reply)
        server.start()
        remote = RemotePrefixTokenStore(path)
        assert remote.lookup([b"k" * 32]) is None
        server.join()
    assert "items" in str(warn.call_args_list[0].args[1])


def test_the_cache_logs_how_many_tokens_it_reused(hf_tokenizer, monkeypatch):
    info = Mock()
    monkeypatch.setattr("vllm.tokenizers.prefix_token_cache.logger.info", info)
    monkeypatch.setattr(prefix_token_cache, "_LOG_EVERY", 2)
    tokenizer = get_deepseek_v41_tokenizer(hf_tokenizer)
    text = _render(tokenizer, list(_session(True))[1], True)
    cache = _cache(hf_tokenizer)
    cache.encode(text, _encode(hf_tokenizer))
    cache.encode(text, _encode(hf_tokenizer))
    logged = [c.args for c in info.call_args_list if "tokens reused" in c.args[0]]
    assert logged == [(logged[0][0], 1, 2, 50.0)]


def test_a_broken_peer_does_not_stop_the_store(hf_tokenizer, socket_dir):
    path = os.path.join(socket_dir, "s")
    store = PrefixTokenStore(2**30, ttl_s=1800)
    server = serve_prefix_token_store(path, store)
    for junk in (b"X", b"L\xff\xff\xff\xff", b"S" + b"\x00" * 7):
        with socket.socket(socket.AF_UNIX) as peer:
            peer.connect(path)
            peer.sendall(junk)
    test_text = _render(
        get_deepseek_v41_tokenizer(hf_tokenizer), list(_session(True))[0], True
    )
    cache = _cache(hf_tokenizer, store=RemotePrefixTokenStore(path))
    encode = _encode(hf_tokenizer)
    cache.encode(test_text, encode)
    assert cache.encode(test_text, encode) == encode(test_text)
    assert cache.hits == 1
    server.shutdown()
    server.server_close()


def test_launcher_shares_its_store(monkeypatch, socket_dir):
    # setenv first, so teardown removes what the launcher sets.
    monkeypatch.setenv(STORE_PATH_ENV, "")
    monkeypatch.delenv(STORE_PATH_ENV)
    monkeypatch.setenv("TMPDIR", socket_dir)
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.setenv("VLLM_PREFIX_TOKEN_CACHE_MB", "0")
    assert start_shared_prefix_token_store() is None
    assert STORE_PATH_ENV not in os.environ
    assert make_prefix_token_store() is None
    monkeypatch.setenv("VLLM_PREFIX_TOKEN_CACHE_MB", "1")
    assert isinstance(make_prefix_token_store(), PrefixTokenStore)
    server = start_shared_prefix_token_store()
    assert server is not None
    try:
        assert os.path.exists(os.environ[STORE_PATH_ENV])
        assert isinstance(make_prefix_token_store(), RemotePrefixTokenStore)
    finally:
        server.shutdown()
        server.server_close()


def test_launcher_without_a_socket_leaves_each_server_its_own(monkeypatch, socket_dir):
    monkeypatch.setenv(STORE_PATH_ENV, "")
    monkeypatch.delenv(STORE_PATH_ENV)
    monkeypatch.setenv("VLLM_PREFIX_TOKEN_CACHE_MB", "1")
    # Longer than a Unix socket path may be.
    deep = os.path.join(socket_dir, "d" * 120)
    os.mkdir(deep)
    monkeypatch.setenv("TMPDIR", deep)
    monkeypatch.setattr(tempfile, "tempdir", None)
    assert start_shared_prefix_token_store() is None
    assert STORE_PATH_ENV not in os.environ
    assert isinstance(make_prefix_token_store(), PrefixTokenStore)
    assert os.listdir(deep) == []


def test_cache_settings_are_known_and_not_compile_factors():
    names = (
        "VLLM_PREFIX_TOKEN_CACHE_MB",
        "VLLM_PREFIX_TOKEN_CACHE_TTL_S",
        STORE_PATH_ENV,
    )
    factors = envs.compile_factors()
    for name in names:
        assert name in envs.environment_variables
        assert name not in factors


@pytest.fixture(scope="module")
def glm_tokenizer():
    return get_tokenizer("zai-org/GLM-5.3-Flash")


@pytest.mark.parametrize("clear_thinking", [False, True])
@pytest.mark.parametrize("tools", [True, False], ids=["tools", "no_tools"])
def test_glm_turns_reuse_through_the_hf_renderer(
    glm_tokenizer, monkeypatch, tools, clear_thinking
):
    # GLM keeps earlier reasoning by default, so every turn extends the last.
    # clear_thinking drops it once a user speaks, so those turns reuse less.
    monkeypatch.delenv(STORE_PATH_ENV, raising=False)
    monkeypatch.setenv("VLLM_PREFIX_TOKEN_CACHE_MB", "1")
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            renderer_num_workers=1,
            supports_multimodal_inputs=False,
            multimodal_config=None,
            hf_config=SimpleNamespace(),
        ),
        parallel_config=SimpleNamespace(_api_process_rank=0),
    )
    renderer = HfRenderer(config, glm_tokenizer)  # type: ignore[arg-type]
    cache = renderer._prefix_token_cache
    assert cache is not None
    assert {"<|user|>", "<|assistant|>", "<think>", "</think>"} <= set(
        boundary_tokens(glm_tokenizer.backend_tokenizer)
    )
    params = TokenizeParams(max_total_tokens=100_000, add_special_tokens=False)
    encode = _encode(glm_tokenizer)
    previous_text, previous_len, partial = None, 0, 0
    for messages in _session(tools, arguments=dict):
        text = glm_tokenizer.apply_chat_template(
            messages,
            tools=TOOLS if tools else None,
            tokenize=False,
            add_generation_prompt=True,
            clear_thinking=clear_thinking,
        )
        reused_before = cache.reused_tokens
        ids = renderer._tokenize_prompt({"prompt": text}, params)["prompt_token_ids"]
        assert ids == encode(text)
        reused = cache.reused_tokens - reused_before
        if previous_text is None:
            assert reused == 0
        elif text.startswith(previous_text):
            assert reused == previous_len
        else:
            partial += 1
            assert 0 < reused < previous_len
        previous_text, previous_len = text, len(ids)
    assert partial == (2 if tools and clear_thinking else 0)
