# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reading safetensors checkpoints without memory-mapping them first.

Opening a shard with ``safetensors.safe_open`` maps the whole file and parses
the header from the mapping. On a filesystem with a large readahead window,
such as CephFS mounted with ``rasize=1073741824``, that first touch reads far
past the header: a 5.1 GiB shard read whole, and 32 GiB of a 94.6 GiB one.
The helpers here read only what is asked for:

- tensor names from the checkpoint's index, or from the header with two
  ``pread`` calls on a descriptor told not to read ahead;
- large tensors as views of a mapping that nothing touches, so that a loader
  that reads them past the page cache (the DeepSeek-V4.1 Engram tables) does
  not first pull them in through it;
- a file range into memory with several concurrent direct reads.
"""

import json
import mmap
import os
import struct
import warnings
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from typing import Any

import torch

# A header larger than this is not a safetensors header (the format caps it
# at 100 MB).
_MAX_HEADER_BYTES = 100_000_000

_DTYPES: dict[str, torch.dtype] = {
    name: dtype
    for name, dtype in {
        "BOOL": torch.bool,
        "U8": torch.uint8,
        "I8": torch.int8,
        "I16": torch.int16,
        "U16": getattr(torch, "uint16", None),
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "I32": torch.int32,
        "U32": getattr(torch, "uint32", None),
        "F32": torch.float32,
        "I64": torch.int64,
        "U64": getattr(torch, "uint64", None),
        "F64": torch.float64,
        "F8_E4M3": getattr(torch, "float8_e4m3fn", None),
        "F8_E5M2": getattr(torch, "float8_e5m2", None),
        "F8_E8M0": getattr(torch, "float8_e8m0fnu", None),
    }.items()
    if dtype is not None
}


def _open_without_readahead(path: str) -> int:
    fd = os.open(path, os.O_RDONLY)
    if hasattr(os, "posix_fadvise"):
        with suppress(OSError):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
    return fd


def _pread_exact(fd: int, size: int, offset: int) -> bytes:
    chunks: list[bytes] = []
    done = 0
    while done < size:
        chunk = os.pread(fd, size - done, offset + done)
        if not chunk:
            raise ValueError(f"file ends {size - done} bytes short at {offset}")
        chunks.append(chunk)
        done += len(chunk)
    return b"".join(chunks)


def _read_header(fd: int) -> tuple[dict[str, Any], int]:
    (size,) = struct.unpack("<Q", _pread_exact(fd, 8, 0))
    if size > _MAX_HEADER_BYTES:
        raise ValueError(f"a safetensors header of {size} bytes")
    return json.loads(_pread_exact(fd, size, 8)), 8 + size


def read_safetensors_header(path: str) -> tuple[dict[str, Any], int]:
    """A safetensors file's header, without ``__metadata__``, and the offset
    its data starts at. Reads only the header, past no readahead window."""
    fd = _open_without_readahead(path)
    try:
        header, data_start = _read_header(fd)
    finally:
        os.close(fd)
    header.pop("__metadata__", None)
    return header, data_start


def safetensors_names_by_file(
    files: Iterable[str], index_file: str | None = None
) -> dict[str, list[str]]:
    """The tensor names in each of ``files``.

    Names come from the index (``index_file``, such as
    ``model.safetensors.index.json``) beside a file when the index lists it,
    and otherwise from the file's header. No file is mapped.
    """
    files = list(files)
    indexed: dict[str, dict[str, list[str]]] = {}
    names: dict[str, list[str]] = {}
    for path in files:
        folder = os.path.dirname(path)
        if folder not in indexed:
            indexed[folder] = {}
            if index_file is not None:
                with suppress(OSError, ValueError, AttributeError):
                    with open(os.path.join(folder, index_file)) as f:
                        weight_map = json.load(f)["weight_map"]
                    for name, file in weight_map.items():
                        indexed[folder].setdefault(file, []).append(name)
        listed = indexed[folder].get(os.path.basename(path))
        names[path] = listed if listed is not None else safetensors_names(path)
    return names


def safetensors_names(path: str) -> list[str]:
    """The tensor names in a safetensors file, from its header."""
    return list(read_safetensors_header(path)[0])


def mapped_safetensors_tensors(
    path: str,
    names: Iterable[str] | None = None,
    *,
    map_min_bytes: int = 64 << 20,
) -> list[tuple[str, torch.Tensor]]:
    """``names`` (by default all) of a safetensors file, in data order.

    A tensor of at least ``map_min_bytes`` is a view of a read-only mapping of
    the file that nothing has touched, so that none of it is read until it is
    used; a smaller one is read into memory. The mapping lives as long as a
    view of it does.
    """
    fd = _open_without_readahead(path)
    try:
        header, data_start = _read_header(fd)
        header.pop("__metadata__", None)
        wanted = header.keys() if names is None else set(names)
        entries = sorted(
            ((name, header[name]) for name in wanted),
            key=lambda item: item[1]["data_offsets"][0],
        )
        mapping: mmap.mmap | None = None
        tensors: list[tuple[str, torch.Tensor]] = []
        for name, info in entries:
            dtype = _DTYPES.get(info["dtype"])
            if dtype is None:
                raise ValueError(f"{path}: {name} has dtype {info['dtype']}")
            begin, end = info["data_offsets"]
            nbytes = end - begin
            shape = info["shape"]
            if nbytes == 0:
                tensor = torch.empty(shape, dtype=dtype)
            elif nbytes >= map_min_bytes:
                if mapping is None:
                    mapping = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
                with warnings.catch_warnings():
                    # Read-only: the views are only ever read from.
                    warnings.simplefilter("ignore", UserWarning)
                    flat = torch.frombuffer(
                        mapping,
                        dtype=torch.uint8,
                        count=nbytes,
                        offset=data_start + begin,
                    )
                tensor = flat.view(dtype).view(shape)
            else:
                data = bytearray(_pread_exact(fd, nbytes, data_start + begin))
                tensor = torch.frombuffer(data, dtype=torch.uint8).view(dtype)
                tensor = tensor.view(shape)
            tensors.append((name, tensor))
        return tensors
    finally:
        os.close(fd)


# The span each concurrent read starts on a multiple of, so that every range
# keeps the alignment of the first and a block-aligned filesystem takes it.
READ_SPLIT_BYTES = 64 << 20

Reader = Callable[[int, memoryview, int], bool]


def read_ranges(nbytes: int, parts: int) -> list[tuple[int, int]]:
    """``[0, nbytes)`` cut into at most ``parts`` contiguous ranges, each but
    the last a multiple of ``READ_SPLIT_BYTES``."""
    if nbytes <= 0:
        return []
    blocks = -(-nbytes // READ_SPLIT_BYTES)
    parts = max(1, min(parts, blocks))
    per_part = -(-blocks // parts) * READ_SPLIT_BYTES
    return [
        (start, min(start + per_part, nbytes)) for start in range(0, nbytes, per_part)
    ]


def read_concurrently(
    fd: int, target: memoryview, offset: int, reader: Reader, parts: int
) -> bool:
    """Fill ``target`` with the file's bytes from ``offset`` by running
    ``reader`` on up to ``parts`` ranges at once; False if any range fails,
    with ``target`` then in an unknown state."""
    ranges = read_ranges(len(target), parts)
    if len(ranges) <= 1:
        return reader(fd, target, offset)
    with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
        results = list(
            pool.map(lambda r: reader(fd, target[r[0] : r[1]], offset + r[0]), ranges)
        )
    return all(results)
