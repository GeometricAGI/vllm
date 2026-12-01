# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from types import SimpleNamespace
from typing import cast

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

from vllm.renderers.base import BaseRenderer
from vllm.renderers.deepseek_v4 import _V41_BOUNDARY_TOKENS, DeepseekV41Renderer
from vllm.renderers.params import TokenizeParams
from vllm.renderers.registry import RENDERER_REGISTRY
from vllm.tokenizers.deepseek_v41 import get_deepseek_v41_tokenizer
from vllm.tokenizers.deepseek_v41_encoding import bos_token, dsml_token
from vllm.tokenizers.prefix_token_cache import PrefixTokenCache, unsafe_reason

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


def _session(tools: bool):
    """Each request of an agent session, which resends its whole history."""
    messages: list[dict] = [
        {"role": "system", "content": "You are a coding agent.\n"},
        {"role": "user", "content": "Fix the bug in main.py 123"},
    ]
    yield list(messages)
    for turn in range(6):
        call = {
            "id": f"call_{turn}",
            "type": "function",
            "function": {
                "name": "read_file",
                "arguments": json.dumps({"path": f"src/{turn}.py"}),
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
    raw.add_tokens([*_V41_BOUNDARY_TOKENS, dsml_token])
    return TokenizersBackend(tokenizer_object=raw)


def _encode(tokenizer):
    return lambda text: tokenizer(text, add_special_tokens=False)["input_ids"]


def _cache(hf_tokenizer, max_bytes=2**30):
    return PrefixTokenCache(
        hf_tokenizer.backend_tokenizer, _V41_BOUNDARY_TOKENS, max_bytes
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
            assert cache._bytes <= 2048


def test_superseded_prompts_are_released(hf_tokenizer):
    tokenizer = get_deepseek_v41_tokenizer(hf_tokenizer)
    cache = _cache(hf_tokenizer)
    for messages in _session(True):
        cache.encode(_render(tokenizer, messages, True), _encode(hf_tokenizer))
    # Each turn extends the last, so only the latest is held.
    assert len(cache._lru) == 1


def test_max_length(hf_tokenizer):
    tokenizer = get_deepseek_v41_tokenizer(hf_tokenizer)
    first, second = list(_session(True))[:2]
    cache = _cache(hf_tokenizer)
    encode = _encode(hf_tokenizer)
    n = len(encode(_render(tokenizer, first, True)))
    # A result that reaches max_length may be truncated, so it is not cached.
    cache.encode(_render(tokenizer, first, True), encode, max_length=n)
    assert not cache._lru
    cache.encode(_render(tokenizer, first, True), encode)
    # A reused prefix that would reach it leaves the full encode to the caller.
    assert cache.encode(_render(tokenizer, second, True), encode, max_length=n) is None


def _tokenizer(*added: AddedToken, normalizer=None) -> Tokenizer:
    raw = Tokenizer(models.BPE())
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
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
        (_tokenizer(AddedToken("<u>", rstrip=True)), "strips whitespace"),
        (_tokenizer(AddedToken("<u>"), AddedToken("<u>x")), "overlaps"),
        (_tokenizer(AddedToken("<u>"), AddedToken("a<u")), "overlaps"),
        (_tokenizer(AddedToken("<u>"), AddedToken(">b")), "overlaps"),
        (_tokenizer(AddedToken("<v>")), "not an added token"),
    ],
)
def test_unsafe_reason(tokenizer, reason):
    found = unsafe_reason(tokenizer, ["<u>"])
    if reason is None:
        assert found is None
    else:
        assert found is not None and reason in found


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


def test_text_prompts_carry_the_salt_before_tokenization():
    prompts = [{"prompt": "a"}, {"prompt_token_ids": [1]}]
    salted = BaseRenderer._salt_text_prompts(prompts, {"cache_salt": "s"})
    assert salted == [{"prompt": "a", "cache_salt": "s"}, {"prompt_token_ids": [1]}]
    assert prompts[0] == {"prompt": "a"}
    assert BaseRenderer._salt_text_prompts(prompts, None) == prompts
