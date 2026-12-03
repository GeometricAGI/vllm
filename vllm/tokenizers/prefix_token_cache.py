# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reuse the token ids of a prompt prefix that was already tokenized.

A chat session resends its whole history on every turn, so each prompt
repeats the previous one and adds a little. A Hugging Face fast tokenizer
matches added tokens in the text first and encodes the text between them
independently, so the ids of a text that ends with an added token are a prefix
of the ids of every text that extends it. `PrefixTokenCache` cuts a prompt at
each occurrence of the tokenizer's added tokens (the boundaries), keys each
cut by a SHA-256 of the UTF-8 text before it, and encodes only the text after
the longest cut a `PrefixTokenStore` holds ids for. No text is kept.

The ids it returns equal a full encode as long as every occurrence of a
boundary string is matched as that token. The tokenizer splits the raw text
at added tokens it matches before normalizing, then normalizes and
pre-tokenizes each piece on its own, so the text after a boundary encodes the
same alone. `unsafe_reason` refuses a tokenizer where that can fail: special
tokens split as text, a pre-tokenizer that treats the start of the text
apart, or a boundary token that is matched after the normalizer, strips
whitespace or overlaps another added token. `boundary_tokens` leaves out the
added tokens it refuses, and `make_prefix_token_cache` also checks, through
the tokenizer the renderer calls, that each boundary splits an encode
exactly.

With more than one API server, the launcher holds one store for all of them
(`start_shared_prefix_token_store`) and each reaches it over a Unix socket,
so a session's turns hit whichever server they reach. A store that cannot be
reached is a miss: the prompt is tokenized in full.
"""

import atexit
import hashlib
import json
import math
import os
import shutil
import socket
import socketserver
import struct
import tempfile
import threading
import time
import weakref
from array import array
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence

import numpy as np
import regex as re
from tokenizers import Tokenizer

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)

# Set by the launcher for the API servers it starts: the shared store's socket.
STORE_PATH_ENV = "VLLM_PREFIX_TOKEN_STORE"

_KEY_BYTES = hashlib.sha256().digest_size
# Memory per boundary besides its ids: the 32-byte digest object, its list and
# index slots, the index's tuple and the token end. Measured 184 to 233 bytes.
_BYTES_PER_BOUNDARY = 256
_LOG_EVERY = 1000
# More keys or ids than a 1M-token prompt can have is a broken peer.
_MAX_ITEMS = 1 << 24
_SOCKET_TIMEOUT_S = 2.0
_RECONNECT_AFTER_S = 5.0
_SWEEP_MIN_S = 1.0

Hit = tuple[int, int, bytes]
"""A store hit: the entry's id, the boundary's index, and the ids before it."""


class _Entry:
    __slots__ = ("ids", "keys", "token_ends", "live", "nbytes", "used")

    def __init__(self, ids: array, keys: list[bytes], token_ends: list[int]):
        self.ids = ids
        self.keys = keys
        self.token_ends = token_ends
        self.live = 0
        self.nbytes = ids.itemsize * len(ids) + _BYTES_PER_BOUNDARY * len(keys)
        self.used = 0.0


def _overlapping(contents: Sequence[str]) -> dict[str, str]:
    """For each of `contents` whose match can hide or shift a match of another
    next to it (one holds the other, or ends with the other's start), the
    first such other."""
    order = {c: i for i, c in enumerate(contents)}
    found: dict[str, str] = {}

    def link(a: str, b: str) -> None:
        for x, y in ((a, b), (b, a)):
            if x not in found or order[y] < order[found[x]]:
                found[x] = y

    starts: dict[str, list[str]] = {}
    for c in contents:
        for n in range(1, len(c)):
            starts.setdefault(c[:n], []).append(c)
    for c in contents:
        for i in range(len(c)):
            for j in range(i + 1, len(c) + 1):
                inner = c[i:j]
                if inner != c and inner in order:
                    link(c, inner)
        for n in range(1, len(c)):
            for other in starts.get(c[-n:], ()):
                if other != c:
                    link(c, other)
    return found


def _first_only_pre_tokenizer(pre_tokenizer: dict | None) -> str | None:
    """A pre-tokenizer that changes only the text's first segment, which a
    tail encoded alone would start."""
    if pre_tokenizer is None:
        return None
    if pre_tokenizer.get("type") == "Sequence":
        for inner in pre_tokenizer.get("pretokenizers", []):
            if found := _first_only_pre_tokenizer(inner):
                return found
        return None
    if pre_tokenizer.get("prepend_scheme") == "first":
        return pre_tokenizer.get("type")
    return None


def _added_tokens(tokenizer: Tokenizer) -> dict:
    return {t.content: t for t in tokenizer.get_added_tokens_decoder().values()}


def _token_reasons(tokenizer: Tokenizer, config: dict) -> dict[str, str]:
    """Why each added token that a cut there could move is refused."""
    normalizer = config.get("normalizer")
    if normalizer == {"type": "Sequence", "normalizers": []}:
        normalizer = None
    added = _added_tokens(tokenizer)
    overlapping = _overlapping(list(added))
    # A single-word token right after a boundary that ends in a word character
    # does not match in the full text, but would at the start of the tail.
    single_word = next((c for c, t in added.items() if t.single_word), None)
    reasons: dict[str, str] = {}
    for content, token in added.items():
        if not content:
            reasons[content] = "an added token is empty"
        elif token.lstrip or token.rstrip or token.single_word:
            reasons[content] = (
                f"{content!r} strips whitespace or matches whole words only"
            )
        elif single_word is not None and re.match(r"\w", content[-1]):
            reasons[content] = (
                f"{content!r} ends in a word character, which stops the "
                f"single-word token {single_word!r} matching after it"
            )
        elif normalizer is not None and token.normalized:
            reasons[content] = (
                f"{content!r} is matched after the {normalizer.get('type')} normalizer"
            )
        elif content in overlapping:
            reasons[content] = (
                f"{content!r} overlaps the added token {overlapping[content]!r}"
            )
    return reasons


def boundary_tokens(tokenizer: Tokenizer) -> list[str]:
    """The added tokens of `tokenizer` that a prompt can be cut at."""
    reasons = _token_reasons(tokenizer, json.loads(tokenizer.to_str()))
    return [c for c in _added_tokens(tokenizer) if c not in reasons]


def unsafe_reason(tokenizer: Tokenizer, boundary_tokens: Iterable[str]) -> str | None:
    """Why splicing ids at `boundary_tokens` could differ from a full encode."""
    if tokenizer.encode_special_tokens:
        return "the tokenizer splits special tokens as text"
    config = json.loads(tokenizer.to_str())
    if first_only := _first_only_pre_tokenizer(config.get("pre_tokenizer")):
        return f"the {first_only} pre-tokenizer prepends to the first segment only"
    added = _added_tokens(tokenizer)
    reasons = _token_reasons(tokenizer, config)
    for content in boundary_tokens:
        if content not in added:
            return f"{content!r} is not an added token"
        if content in reasons:
            return reasons[content]
    return None


_PROBE_CONTEXTS = (("Hi there", " hello\n world"), ("\n\n", "  x1 é"))


def splice_mismatch(
    encode: Callable[[str], list[int]], boundary_tokens: Iterable[str]
) -> str | None:
    """A boundary token after which `encode` of the rest alone differs from
    a full encode, as a tokenizer's own wrapping of the encode could make it."""
    for before, after in _PROBE_CONTEXTS:
        tail = encode(after)
        for content in boundary_tokens:
            head = before + content
            if encode(head) + tail != encode(head + after):
                return f"the text after {content!r} encodes differently alone"
    return None


class PrefixTokenStore:
    """Token ids of recent prompts, by the key of each of their boundaries.

    Args:
        max_bytes: Memory budget; least recently used prompts go first.
        ttl_s: A prompt not used for this long goes, whatever the budget;
            `math.inf` keeps prompts until the budget needs their memory.
        clock: Monotonic seconds.

    """

    def __init__(
        self,
        max_bytes: int,
        ttl_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_bytes = max_bytes
        self._ttl_s = ttl_s
        self._clock = clock
        self._index: dict[bytes, tuple[_Entry, int]] = {}
        self._entries: OrderedDict[int, _Entry] = OrderedDict()
        self._ids_of: dict[_Entry, int] = {}
        self._next_id = 0
        self._bytes = 0
        self._lock = threading.Lock()
        self.lookups = 0
        self.hits = 0

    @property
    def ttl_s(self) -> float:
        return self._ttl_s

    @property
    def nbytes(self) -> int:
        return self._bytes

    def __len__(self) -> int:
        return len(self._entries)

    def lookup(self, keys: Sequence[bytes]) -> Hit | None:
        """The ids before the last of `keys` that the store holds."""
        with self._lock:
            now = self._clock()
            self._expire(now)
            self.lookups += 1
            hit = None
            for i in range(len(keys) - 1, -1, -1):
                found = self._index.get(keys[i])
                # Equal prefixes hold equally many boundaries.
                if found is not None and found[1] == i:
                    entry = found[0]
                    entry_id = self._ids_of[entry]
                    entry.used = now
                    self._entries.move_to_end(entry_id)
                    self.hits += 1
                    hit = (entry_id, i, entry.ids[: entry.token_ends[i]].tobytes())
                    break
            if self.lookups % _LOG_EVERY == 0:
                logger.info(
                    "Prefix token store: %d of %d prompts hit; %d prompts, "
                    "%.1f MiB held",
                    self.hits,
                    self.lookups,
                    len(self._entries),
                    self._bytes / 2**20,
                )
            return hit

    def store(
        self,
        keys: Sequence[bytes],
        base: tuple[int, int] | None,
        tail_ends: Sequence[int],
        tail: bytes,
    ) -> None:
        """Keep a prompt: the ids of a hit's `base` (entry id, boundary index)
        followed by `tail`, whose boundaries end at `tail_ends`. A base that
        has gone since its lookup drops the prompt."""
        ids = array("I")
        head_ends: list[int] = []
        with self._lock:
            now = self._clock()
            self._expire(now)
            if base is not None:
                entry = self._entries.get(base[0])
                i = base[1]
                if (
                    entry is None
                    or i >= min(len(entry.keys), len(keys))
                    or entry.keys[i] != keys[i]
                ):
                    return
                ids = entry.ids[: entry.token_ends[i]]
                head_ends = entry.token_ends[: i + 1]
            head_len = len(ids)
            ids.frombytes(tail)
            token_ends = head_ends + [head_len + end for end in tail_ends]
            if not keys or len(token_ends) != len(keys):
                return
            del ids[token_ends[-1] :]
            entry = _Entry(ids, list(keys), token_ends)
            entry.used = now
            self._insert(entry)

    def expire(self) -> None:
        """Drop the prompts unused for the TTL."""
        with self._lock:
            self._expire(self._clock())

    def _expire(self, now: float) -> None:
        while self._entries:
            oldest = next(iter(self._entries.values()))
            if now - oldest.used < self._ttl_s:
                break
            self._evict(oldest)

    def _insert(self, entry: _Entry) -> None:
        for i, key in enumerate(entry.keys):
            old = self._index.get(key)
            if old is not None:
                self._release(old[0])
            self._index[key] = (entry, i)
        entry.live = len(entry.keys)
        entry_id = self._next_id
        self._next_id += 1
        self._entries[entry_id] = entry
        self._ids_of[entry] = entry_id
        self._bytes += entry.nbytes
        while self._bytes > self._max_bytes and self._entries:
            self._evict(next(iter(self._entries.values())))

    def _evict(self, entry: _Entry) -> None:
        for key in entry.keys:
            current = self._index.get(key)
            if current is not None and current[0] is entry:
                del self._index[key]
        entry.live = 0
        self._drop(entry)

    def _release(self, entry: _Entry) -> None:
        entry.live -= 1
        if entry.live == 0:
            self._drop(entry)

    def _drop(self, entry: _Entry) -> None:
        entry_id = self._ids_of.pop(entry, None)
        if entry_id is not None:
            del self._entries[entry_id]
            self._bytes -= entry.nbytes


def _recv_exactly(sock: socket.socket, n: int) -> bytearray:
    buf = bytearray(n)
    view = memoryview(buf)
    while view:
        got = sock.recv_into(view)
        if not got:
            raise ConnectionError("prefix token store connection closed")
        view = view[got:]
    return buf


def _recv_count(sock: socket.socket) -> int:
    (n,) = struct.unpack("<I", _recv_exactly(sock, 4))
    if n > _MAX_ITEMS:
        raise ValueError(f"{n} items")
    return n


def _recv_keys(sock: socket.socket) -> list[bytes]:
    data = bytes(_recv_exactly(sock, _recv_count(sock) * _KEY_BYTES))
    return [data[i : i + _KEY_BYTES] for i in range(0, len(data), _KEY_BYTES)]


class RemotePrefixTokenStore:
    """A `PrefixTokenStore` in another process, over its Unix socket.

    Each thread keeps its own connection. Any failure is a miss or a dropped
    store, and the next attempt waits `_RECONNECT_AFTER_S`. Each outage logs
    a warning, and the first connection after it says so.
    """

    def __init__(self, path: str) -> None:
        self._path = path
        self._local = threading.local()
        self._retry_at = 0.0
        self._reachable: bool | None = None

    def lookup(self, keys: Sequence[bytes]) -> Hit | None:
        try:
            sock = self._connection()
            if sock is None:
                return None
            sock.sendall(b"L" + struct.pack("<I", len(keys)) + b"".join(keys))
            entry_id, i, n = struct.unpack("<qII", _recv_exactly(sock, 16))
            if entry_id < 0:
                return None
            if n > _MAX_ITEMS:
                raise ValueError(f"a reply of {n} items")
            return entry_id, i, bytes(_recv_exactly(sock, 4 * n))
        except (OSError, ValueError, struct.error) as e:
            self._disconnect(e)
            return None

    def store(
        self,
        keys: Sequence[bytes],
        base: tuple[int, int] | None,
        tail_ends: Sequence[int],
        tail: bytes,
    ) -> None:
        try:
            sock = self._connection()
            if sock is None:
                return
            base_id, base_i = base if base is not None else (-1, 0)
            sock.sendall(
                b"S"
                + struct.pack("<qII", base_id, base_i, len(keys))
                + b"".join(keys)
                + struct.pack("<I", len(tail_ends))
                + array("I", tail_ends).tobytes()
                + struct.pack("<I", len(tail) // 4)
                + tail
            )
        except (OSError, ValueError, struct.error) as e:
            self._disconnect(e)

    def _connection(self) -> socket.socket | None:
        sock = getattr(self._local, "sock", None)
        if sock is not None:
            return sock
        if time.monotonic() < self._retry_at:
            return None
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(_SOCKET_TIMEOUT_S)
        try:
            sock.connect(self._path)
        except OSError:
            sock.close()
            raise
        if self._reachable is False:
            logger.info("Prefix token store reachable again")
        self._reachable = True
        self._local.sock = sock
        return sock

    def _disconnect(self, error: Exception) -> None:
        if self._reachable is not False:
            logger.warning(
                "Prefix token store unreachable, tokenizing in full: %s", error
            )
        self._reachable = False
        sock = getattr(self._local, "sock", None)
        if sock is not None:
            sock.close()
            self._local.sock = None
        self._retry_at = time.monotonic() + _RECONNECT_AFTER_S


def _start_sweeper(store: PrefixTokenStore, stopped: threading.Event) -> None:
    """Drop `store`'s idle prompts without traffic, until `stopped` is set or
    the store is gone."""
    if math.isinf(store.ttl_s):
        return
    interval = max(_SWEEP_MIN_S, min(60.0, store.ttl_s / 4))
    ref = weakref.ref(store)

    def sweep() -> None:
        while not stopped.wait(interval):
            live = ref()
            if live is None:
                return
            live.expire()
            del live

    threading.Thread(target=sweep, name="prefix-token-store-ttl", daemon=True).start()


class PrefixTokenStoreServer(socketserver.ThreadingUnixStreamServer):
    """Serves a store and expires its idle prompts until `shutdown`."""

    daemon_threads = True

    def __init__(self, path: str, handler: type, store: PrefixTokenStore) -> None:
        super().__init__(path, handler)
        self._stopped = threading.Event()
        threading.Thread(
            target=self.serve_forever, name="prefix-token-store", daemon=True
        ).start()
        _start_sweeper(store, self._stopped)

    def shutdown(self) -> None:
        self._stopped.set()
        super().shutdown()


def serve_prefix_token_store(
    path: str, store: PrefixTokenStore
) -> PrefixTokenStoreServer:
    """Serve `store` on a Unix socket at `path`, on daemon threads."""

    class Handler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            sock = self.request
            try:
                while op := sock.recv(1):
                    if op == b"L":
                        hit = store.lookup(_recv_keys(sock))
                        if hit is None:
                            sock.sendall(struct.pack("<qII", -1, 0, 0))
                        else:
                            entry_id, i, ids = hit
                            sock.sendall(
                                struct.pack("<qII", entry_id, i, len(ids) // 4) + ids
                            )
                    elif op == b"S":
                        base_id, base_i, n_keys = struct.unpack(
                            "<qII", _recv_exactly(sock, 16)
                        )
                        if n_keys > _MAX_ITEMS:
                            return
                        data = bytes(_recv_exactly(sock, n_keys * _KEY_BYTES))
                        keys = [
                            data[i : i + _KEY_BYTES]
                            for i in range(0, len(data), _KEY_BYTES)
                        ]
                        ends = array("I")
                        ends.frombytes(_recv_exactly(sock, 4 * _recv_count(sock)))
                        tail = bytes(_recv_exactly(sock, 4 * _recv_count(sock)))
                        base = (base_id, base_i) if base_id >= 0 else None
                        store.store(keys, base, ends.tolist(), tail)
                    else:
                        return
            except (OSError, ValueError, struct.error) as e:
                logger.debug("Prefix token store connection ended: %s", e)

    return PrefixTokenStoreServer(path, Handler, store)


def start_shared_prefix_token_store() -> PrefixTokenStoreServer | None:
    """In the launcher, before it starts the API servers: serve one store for
    all of them, from this process's memory, so it lives and dies with it.
    Without a socket, each API server keeps a store of its own."""
    if envs.VLLM_PREFIX_TOKEN_CACHE_MB <= 0:
        return None
    directory = None
    try:
        directory = tempfile.mkdtemp(prefix="vllm-prefix-tokens-")
        path = os.path.join(directory, "store.sock")
        server = serve_prefix_token_store(path, _local_store())
    except OSError as e:
        if directory is not None:
            shutil.rmtree(directory, ignore_errors=True)
        logger.warning(
            "Prefix token store not shared, each API server keeps its own: %s", e
        )
        return None
    atexit.register(shutil.rmtree, directory, ignore_errors=True)
    os.environ[STORE_PATH_ENV] = path
    logger.info("Prefix token store shared by the API servers at %s", path)
    return server


def _local_store() -> PrefixTokenStore:
    ttl_s = envs.VLLM_PREFIX_TOKEN_CACHE_TTL_S
    return PrefixTokenStore(
        envs.VLLM_PREFIX_TOKEN_CACHE_MB * 2**20,
        ttl_s if ttl_s > 0 else math.inf,
    )


def make_prefix_token_store() -> PrefixTokenStore | RemotePrefixTokenStore | None:
    """The launcher's shared store when it started one, else one of this
    process's own, swept like the shared one; None when the cache is off."""
    if envs.VLLM_PREFIX_TOKEN_CACHE_MB <= 0:
        return None
    if path := os.environ.get(STORE_PATH_ENV):
        return RemotePrefixTokenStore(path)
    store = _local_store()
    _start_sweeper(store, threading.Event())
    return store


def make_prefix_token_cache(tokenizer: object) -> "PrefixTokenCache | None":
    """A cache for `tokenizer` when VLLM_PREFIX_TOKEN_CACHE_MB is set and
    splicing its ids at its added tokens gives a full encode."""
    if envs.VLLM_PREFIX_TOKEN_CACHE_MB <= 0 or tokenizer is None:
        return None
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if not isinstance(backend, Tokenizer):
        logger.warning(
            "Prefix token cache disabled: %s is not a fast tokenizer",
            type(tokenizer).__name__,
        )
        return None

    def encode(text: str) -> list[int]:
        return tokenizer(text, add_special_tokens=False)["input_ids"]  # type: ignore[operator]

    bounds = boundary_tokens(backend)
    reason = (
        "the tokenizer has no added tokens to cut at"
        if not bounds
        else unsafe_reason(backend, bounds) or splice_mismatch(encode, bounds)
    )
    if reason is not None:
        logger.warning("Prefix token cache disabled: %s", reason)
        return None
    store = make_prefix_token_store()
    if store is None:
        return None
    logger.info("Prefix token cache cuts prompts at %d added tokens", len(bounds))
    return PrefixTokenCache(backend, bounds, store)


def _any_of(words: Iterable[bytes]) -> bytes:
    """A pattern that matches any of `words`, with shared prefixes factored.

    A flat alternation retries every word at each place one could start, so
    1,283 words that nearly all start with "<" cost 0.8 s per MB of HTML and
    0.15 s per MB of CJK text. Factored into a trie, each place costs one
    walk down the bytes that still match: 5 to 10 ms per MB of either.
    Where one word is a prefix of another, the longer one matches.
    """
    trie: dict = {}
    for word in words:
        node = trie
        for i in range(len(word)):
            node = node.setdefault(word[i : i + 1], {})
        node[b""] = {}

    # Written out in one pass with an explicit stack, into pieces joined once:
    # a word can be longer than the interpreter's recursion limit, and
    # building each node's pattern from its children's would copy a long
    # unbranched word once per byte.
    pieces: list[bytes] = []
    stack: list[dict | bytes] = [trie]
    while stack:
        item = stack.pop()
        if isinstance(item, bytes):
            pieces.append(item)
            continue
        branches = sorted((byte, child) for byte, child in item.items() if byte)
        if not branches:
            continue
        ends_here = b"" in item
        if len(branches) == 1 and not ends_here:
            byte, child = branches[0]
            pieces.append(re.escape(byte))
            stack.append(child)
            continue
        stack.append(b")?" if ends_here else b")")
        for i, (byte, child) in enumerate(reversed(branches)):
            stack.append(child)
            stack.append(re.escape(byte))
            if i < len(branches) - 1:
                stack.append(b"|")
        pieces.append(b"(?:")
    return b"".join(pieces)


def _compile_any_of(words: Iterable[bytes]) -> "re.Pattern[bytes]":
    """`_any_of(words)` compiled, or the flat alternation where it cannot be.

    The factored pattern nests one group per place the words branch along a
    shared prefix, and the regex parser recurses per group: about 300 levels
    raise RecursionError. No real tokenizer comes near that, but the flat
    pattern has no such limit, so it is the fallback.
    """
    words = list(words)
    try:
        return re.compile(_any_of(words))
    except (RecursionError, re.error):
        logger.warning(
            "Prefix token cache: the boundaries nest too deeply to factor; "
            "searching for them will be slower"
        )
        return re.compile(b"|".join(map(re.escape, words)))


class PrefixTokenCache:
    """Tokenizes a prompt after the longest prefix `store` holds ids for.

    Args:
        tokenizer: The Rust tokenizer, for the boundary tokens' ids.
        boundary_tokens: Added tokens to cut at. Check them with
            `unsafe_reason` first.
        store: Where the ids live.

    """

    def __init__(
        self,
        tokenizer: Tokenizer,
        boundary_tokens: Iterable[str],
        store: PrefixTokenStore | RemotePrefixTokenStore,
    ) -> None:
        self._ids_of: dict[bytes, int] = {}
        for content in boundary_tokens:
            tid = tokenizer.token_to_id(content)
            if tid is None:
                raise ValueError(f"{content!r} is not in the vocabulary")
            self._ids_of[content.encode()] = tid
        # One pass for any number of boundaries; unsafe_reason rules out two
        # that could match at one place, so the order does not matter.
        self._pattern = _compile_any_of(self._ids_of)
        self._boundary_ids = np.array(
            sorted(set(self._ids_of.values())), dtype=np.uint32
        )
        self.store = store
        self._stats_lock = threading.Lock()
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
        may truncate to it: a result that reaches it is never kept, and a
        reused prefix that would reach it returns None, for the caller to
        encode the whole text itself.
        """
        data = text.encode()
        boundaries = self._boundaries(data)
        keys = self._keys(data, boundaries, salt)
        hit = self.store.lookup(keys) if keys else None

        base: tuple[int, int] | None = None
        head_len = 0
        if hit is None:
            ids = encode(text)
            tail_ids = ids
            new_boundaries = boundaries
            keep = max_length is None or len(ids) < max_length
        else:
            entry_id, i, head_bytes = hit
            head = array("I")
            head.frombytes(head_bytes)
            head_len = len(head)
            tail_ids = encode(data[boundaries[i][0] :].decode())
            if max_length is not None and head_len + len(tail_ids) >= max_length:
                return None
            ids = head.tolist() + tail_ids
            base = (entry_id, i)
            new_boundaries = boundaries[i + 1 :]
            keep = True

        with self._stats_lock:
            self.lookups += 1
            self.hits += hit is not None
            self.tokens += len(ids)
            self.reused_tokens += head_len
            if self.lookups % _LOG_EVERY == 0:
                logger.info(
                    "Prefix token cache: %d of %d prompts hit, %.1f%% of their "
                    "tokens reused",
                    self.hits,
                    self.lookups,
                    100 * self.reused_tokens / max(self.tokens, 1),
                )
        if not keep or not keys:
            return ids

        tail = array("I", tail_ids)
        positions = self._positions(tail)
        found_ids = np.frombuffer(tail, dtype=np.uint32)[positions].tolist()
        if found_ids != [tid for _, tid in new_boundaries]:
            # Never expected after unsafe_reason. A text whose boundary tokens
            # are not where its boundary strings are gets a full encode.
            logger.warning_once("Prefix token cache: boundaries do not match")
            return ids if hit is None else encode(text)

        self.store.store(keys, base, (positions + 1).tolist(), tail.tobytes())
        return ids

    def _boundaries(self, data: bytes) -> list[tuple[int, int]]:
        """(end offset, token id) of each boundary string in `data`, in order."""
        return [(m.end(), self._ids_of[m[0]]) for m in self._pattern.finditer(data)]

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
