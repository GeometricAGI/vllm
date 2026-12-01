# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reuse the token ids of a prompt prefix that was already tokenized.

A chat session resends its whole history on every turn, so each prompt
repeats the previous one and adds a little. A Hugging Face fast tokenizer
matches added tokens in the text first and encodes the text between them
independently, so the ids of a text that ends with an added token are a prefix
of the ids of every text that extends it. This cache keeps, for each prompt it
tokenized, the ids up to each occurrence of a few added tokens (the
boundaries), keyed by a SHA-256 of the UTF-8 text up to it, and encodes only
the text after the longest boundary it finds. It keeps no text.

The ids it returns equal a full encode as long as every occurrence of a
boundary string is matched as that token. ``unsafe_reason`` refuses a
tokenizer where that can fail: a normalizer, special tokens split as text, or
a boundary token that strips whitespace or overlaps another added token.
"""

import hashlib
import json
import threading
from array import array
from collections import OrderedDict
from collections.abc import Callable, Iterable

import numpy as np
from tokenizers import Tokenizer

from vllm.logger import init_logger

logger = init_logger(__name__)

# Index overhead per boundary: a 32-byte digest, its dict slot and tuple.
_BYTES_PER_BOUNDARY = 160
_LOG_EVERY = 1000


class _Entry:
    __slots__ = ("ids", "keys", "token_ends", "live", "nbytes")

    def __init__(self, ids: array, keys: list[bytes], token_ends: list[int]):
        self.ids = ids
        self.keys = keys
        self.token_ends = token_ends
        self.live = 0
        self.nbytes = ids.itemsize * len(ids) + _BYTES_PER_BOUNDARY * len(keys)


def _overlaps(a: str, b: str) -> bool:
    """Whether a match of `a` can hide or shift a match of `b` next to it."""
    if a == b:
        return False
    if b in a or a in b:
        return True
    shortest = min(len(a), len(b))
    return any(a.endswith(b[:n]) or b.endswith(a[:n]) for n in range(1, shortest))


def unsafe_reason(tokenizer: Tokenizer, boundary_tokens: Iterable[str]) -> str | None:
    """Why splicing ids at `boundary_tokens` could differ from a full encode."""
    normalizer = json.loads(tokenizer.to_str()).get("normalizer")
    if normalizer is not None and normalizer != {
        "type": "Sequence",
        "normalizers": [],
    }:
        return f"the tokenizer has a normalizer ({normalizer.get('type')})"
    if tokenizer.encode_special_tokens:
        return "the tokenizer splits special tokens as text"
    added = {t.content: t for t in tokenizer.get_added_tokens_decoder().values()}
    for content in boundary_tokens:
        token = added.get(content)
        if token is None:
            return f"{content!r} is not an added token"
        if token.lstrip or token.rstrip or token.single_word:
            return f"{content!r} strips whitespace or matches whole words only"
        other = next((o for o in added if _overlaps(content, o)), None)
        if other is not None:
            return f"{content!r} overlaps the added token {other!r}"
    return None


class PrefixTokenCache:
    """Token ids of recent prompts, reusable up to any boundary token.

    Args:
        tokenizer: The Rust tokenizer, for the boundary tokens' ids.
        boundary_tokens: Added tokens to cut at. Check them with
            `unsafe_reason` first.
        max_bytes: Memory budget; least recently used prompts go first.

    """

    def __init__(
        self,
        tokenizer: Tokenizer,
        boundary_tokens: Iterable[str],
        max_bytes: int,
    ) -> None:
        self._patterns: list[tuple[bytes, int]] = []
        for content in boundary_tokens:
            tid = tokenizer.token_to_id(content)
            if tid is None:
                raise ValueError(f"{content!r} is not in the vocabulary")
            self._patterns.append((content.encode(), tid))
        self._boundary_ids = np.array(
            sorted({tid for _, tid in self._patterns}), dtype=np.uint32
        )
        self._max_bytes = max_bytes
        self._index: dict[bytes, tuple[_Entry, int]] = {}
        self._lru: OrderedDict[_Entry, None] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()
        self.lookups = 0
        self.hits = 0
        self.tokens = 0
        self.reused_tokens = 0

    def encode(
        self,
        text: str,
        encode: Callable[[str], list[int]],
        *,
        salt: str | None = None,
        max_length: int | None = None,
    ) -> list[int] | None:
        """The ids of `text`, as `encode(text)` returns them.

        `encode` must not add special tokens. With `max_length`, `encode`
        may truncate to it: a result that reaches it is never cached, and a
        reused prefix that would reach it returns None, for the caller to
        encode the whole text itself.
        """
        data = text.encode()
        boundaries = self._boundaries(data)
        keys = self._keys(data, boundaries, salt)

        hit: tuple[_Entry, int] | None = None
        with self._lock:
            for i in range(len(keys) - 1, -1, -1):
                found = self._index.get(keys[i])
                # Equal prefixes hold equally many boundaries.
                if found is not None and found[1] == i:
                    hit = found
                    self._lru.move_to_end(found[0])
                    break

        if hit is None:
            ids = encode(text)
            head, head_ends, new_boundaries = array("I"), [], boundaries
            cacheable = max_length is None or len(ids) < max_length
            tail_ids = ids
        else:
            entry, i = hit
            head = entry.ids[: entry.token_ends[i]]
            head_ends = entry.token_ends[: i + 1]
            new_boundaries = boundaries[i + 1 :]
            tail_ids = encode(data[boundaries[i][0] :].decode())
            if max_length is not None and len(head) + len(tail_ids) >= max_length:
                return None
            ids = head.tolist() + tail_ids
            cacheable = True

        self._count(hit is not None, len(ids), len(head))
        if not cacheable or not boundaries:
            return ids

        tail = array("I", tail_ids)
        positions = self._positions(tail)
        found_ids = np.frombuffer(tail, dtype=np.uint32)[positions].tolist()
        if found_ids != [tid for _, tid in new_boundaries]:
            # Never expected after unsafe_reason. A text whose boundary tokens
            # are not where its boundary strings are gets a full encode.
            logger.warning_once("Prefix token cache: boundaries do not match")
            return ids if hit is None else encode(text)

        token_ends = head_ends + (positions + 1 + len(head)).tolist()
        stored = head + tail
        del stored[token_ends[-1] :]
        self._insert(_Entry(stored, keys, token_ends))
        return ids

    def _boundaries(self, data: bytes) -> list[tuple[int, int]]:
        """(end offset, token id) of each boundary string in `data`, in order."""
        found: list[tuple[int, int]] = []
        for pattern, tid in self._patterns:
            step = len(pattern)
            start = data.find(pattern)
            while start >= 0:
                found.append((start + step, tid))
                start = data.find(pattern, start + step)
        found.sort()
        return found

    @staticmethod
    def _keys(
        data: bytes, boundaries: list[tuple[int, int]], salt: str | None
    ) -> list[bytes]:
        h = hashlib.sha256()
        if salt is not None:
            encoded = salt.encode()
            h.update(len(encoded).to_bytes(8, "little") + encoded)
        else:
            h.update(b"\xff" * 8)
        view = memoryview(data)
        keys = []
        start = 0
        for end, _ in boundaries:
            h.update(view[start:end])
            start = end
            keys.append(h.copy().digest())
        return keys

    def _positions(self, ids: array) -> np.ndarray:
        arr = np.frombuffer(ids, dtype=np.uint32)
        return np.flatnonzero(np.isin(arr, self._boundary_ids))

    def _insert(self, entry: _Entry) -> None:
        with self._lock:
            for i, key in enumerate(entry.keys):
                old = self._index.get(key)
                if old is not None:
                    self._release(old[0])
                self._index[key] = (entry, i)
            entry.live = len(entry.keys)
            self._lru[entry] = None
            self._bytes += entry.nbytes
            while self._bytes > self._max_bytes and self._lru:
                oldest = next(iter(self._lru))
                for key in oldest.keys:
                    current = self._index.get(key)
                    if current is not None and current[0] is oldest:
                        del self._index[key]
                oldest.live = 0
                self._drop(oldest)

    def _release(self, entry: _Entry) -> None:
        entry.live -= 1
        if entry.live == 0:
            self._drop(entry)

    def _drop(self, entry: _Entry) -> None:
        if entry in self._lru:
            del self._lru[entry]
            self._bytes -= entry.nbytes

    def _count(self, hit: bool, tokens: int, reused: int) -> None:
        self.lookups += 1
        self.hits += hit
        self.tokens += tokens
        self.reused_tokens += reused
        if self.lookups % _LOG_EVERY == 0:
            logger.info(
                "Prefix token cache: %d of %d prompts hit, %.1f%% of their "
                "tokens reused; %d prompts, %.1f MiB held",
                self.hits,
                self.lookups,
                100 * self.reused_tokens / max(self.tokens, 1),
                len(self._lru),
                self._bytes / 2**20,
            )
