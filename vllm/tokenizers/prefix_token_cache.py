# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reuse the token ids of a prompt prefix that was already tokenized.

A chat session resends its whole history on every turn, so each prompt
repeats the previous one and adds a little. A Hugging Face fast tokenizer
matches added tokens in the text first and encodes the text between them
independently, so the ids of a text that ends with an added token are a prefix
of the ids of every text that extends it. `PrefixTokenCache` cuts a prompt at
each occurrence of a few added tokens (the boundaries), keys each cut by a
SHA-256 of the UTF-8 text before it, and encodes only the text after the
longest cut a `PrefixTokenStore` holds ids for. No text is kept.

The ids it returns equal a full encode as long as every occurrence of a
boundary string is matched as that token. `unsafe_reason` refuses a
tokenizer where that can fail: a normalizer, special tokens split as text, a
pre-tokenizer that treats the start of the text apart, or a boundary token
that strips whitespace or overlaps another added token.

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
from array import array
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence

import numpy as np
from tokenizers import Tokenizer

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)

# Set by the launcher for the API servers it starts: the shared store's socket.
STORE_PATH_ENV = "VLLM_PREFIX_TOKEN_STORE"

_KEY_BYTES = hashlib.sha256().digest_size
# Index overhead per boundary: a 32-byte digest, its dict slot and tuple.
_BYTES_PER_BOUNDARY = 160
_LOG_EVERY = 1000
# More keys or ids than a 1M-token prompt can have is a broken peer.
_MAX_ITEMS = 1 << 24
_SOCKET_TIMEOUT_S = 2.0
_RECONNECT_AFTER_S = 5.0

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


def _overlaps(a: str, b: str) -> bool:
    """Whether a match of `a` can hide or shift a match of `b` next to it."""
    if a == b:
        return False
    if b in a or a in b:
        return True
    shortest = min(len(a), len(b))
    return any(a.endswith(b[:n]) or b.endswith(a[:n]) for n in range(1, shortest))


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


def unsafe_reason(tokenizer: Tokenizer, boundary_tokens: Iterable[str]) -> str | None:
    """Why splicing ids at `boundary_tokens` could differ from a full encode."""
    config = json.loads(tokenizer.to_str())
    normalizer = config.get("normalizer")
    if normalizer is not None and normalizer != {
        "type": "Sequence",
        "normalizers": [],
    }:
        return f"the tokenizer has a normalizer ({normalizer.get('type')})"
    if tokenizer.encode_special_tokens:
        return "the tokenizer splits special tokens as text"
    if first_only := _first_only_pre_tokenizer(config.get("pre_tokenizer")):
        return f"the {first_only} pre-tokenizer prepends to the first segment only"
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
                if entry is None or i >= len(entry.keys) or entry.keys[i] != keys[i]:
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
    store, and the next attempt waits `_RECONNECT_AFTER_S`.
    """

    def __init__(self, path: str) -> None:
        self._path = path
        self._local = threading.local()
        self._retry_at = 0.0

    def lookup(self, keys: Sequence[bytes]) -> Hit | None:
        try:
            sock = self._connection()
            if sock is None:
                return None
            sock.sendall(b"L" + struct.pack("<I", len(keys)) + b"".join(keys))
            entry_id, i, n = struct.unpack("<qII", _recv_exactly(sock, 16))
            if entry_id < 0:
                return None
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
        self._local.sock = sock
        return sock

    def _disconnect(self, error: Exception) -> None:
        logger.warning_once(
            "Prefix token store unreachable, tokenizing in full: %s", error
        )
        sock = getattr(self._local, "sock", None)
        if sock is not None:
            sock.close()
            self._local.sock = None
        self._retry_at = time.monotonic() + _RECONNECT_AFTER_S


class PrefixTokenStoreServer(socketserver.ThreadingUnixStreamServer):
    """Serves a store and expires its idle prompts until `shutdown`."""

    daemon_threads = True

    def __init__(self, path: str, handler: type, store: PrefixTokenStore) -> None:
        super().__init__(path, handler)
        self._stopped = threading.Event()
        threading.Thread(
            target=self.serve_forever, name="prefix-token-store", daemon=True
        ).start()
        interval = max(1.0, min(60.0, store.ttl_s))

        def sweep() -> None:
            while not self._stopped.wait(interval):
                store.expire()

        threading.Thread(
            target=sweep, name="prefix-token-store-ttl", daemon=True
        ).start()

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
    process's own; None when the cache is off."""
    if envs.VLLM_PREFIX_TOKEN_CACHE_MB <= 0:
        return None
    if path := os.environ.get(STORE_PATH_ENV):
        return RemotePrefixTokenStore(path)
    return _local_store()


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
        self._patterns: list[tuple[bytes, int]] = []
        for content in boundary_tokens:
            tid = tokenizer.token_to_id(content)
            if tid is None:
                raise ValueError(f"{content!r} is not in the vocabulary")
            self._patterns.append((content.encode(), tid))
        self._boundary_ids = np.array(
            sorted({tid for _, tid in self._patterns}), dtype=np.uint32
        )
        self.store = store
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

        self.lookups += 1
        self.hits += hit is not None
        self.tokens += len(ids)
        self.reused_tokens += head_len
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
