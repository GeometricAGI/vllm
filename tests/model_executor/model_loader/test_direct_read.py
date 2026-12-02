# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reading safetensors names, tensors and ranges without mapping a shard."""

import json
import os
import sys

import pytest
import torch
from safetensors.torch import safe_open, save_file

from vllm.model_executor.model_loader import direct_read
from vllm.model_executor.model_loader.direct_read import (
    mapped_safetensors_tensors,
    read_concurrently,
    read_ranges,
    safetensors_names_by_file,
)
from vllm.model_executor.model_loader.weight_utils import (
    filter_safetensors_files_by_weight_name,
    safetensors_weights_iterator,
)

INDEX = "model.safetensors.index.json"


def _drafter_unused(name: str) -> bool:
    """A drafter that loads the ``mtp.*`` weights only."""
    return not name.startswith("mtp.")


def _filter_by_safe_open(files, is_unused):
    """The filter as it was: each shard opened with safe_open for its names."""
    kept = []
    for path in files:
        with safe_open(path, framework="pt") as f:
            if not all(is_unused(name) for name in f.keys()):  # noqa: SIM118
                kept.append(path)
    return kept or files


@pytest.fixture
def checkpoint(tmp_path):
    """Five shards, two of them with drafter weights, and their index."""
    shards = {
        "model-00001-of-00005.safetensors": ["embed.weight", "layers.0.w"],
        "model-00002-of-00005.safetensors": ["layers.1.w", "mtp.0.w"],
        "model-00003-of-00005.safetensors": ["layers.2.w", "layers.2.b"],
        "model-00004-of-00005.safetensors": ["mtp.1.w", "mtp.1.norm"],
        "model-00005-of-00005.safetensors": ["head.weight"],
    }
    weight_map = {}
    for file, names in shards.items():
        save_file({name: torch.randn(3, 5) for name in names}, tmp_path / file)
        weight_map |= dict.fromkeys(names, file)
    (tmp_path / INDEX).write_text(json.dumps({"weight_map": weight_map}))
    return [str(tmp_path / file) for file in shards]


class TestShardSelection:
    def test_index_selects_the_shards_safe_open_did(self, checkpoint):
        expected = _filter_by_safe_open(checkpoint, _drafter_unused)

        kept = filter_safetensors_files_by_weight_name(
            checkpoint, _drafter_unused, INDEX
        )

        assert kept == expected == [checkpoint[1], checkpoint[3]]

    def test_headers_select_the_shards_safe_open_did(self, checkpoint):
        expected = _filter_by_safe_open(checkpoint, _drafter_unused)

        kept = filter_safetensors_files_by_weight_name(
            checkpoint, _drafter_unused, index_file=None
        )

        assert kept == expected

    def test_a_shard_the_index_omits_is_read_from_its_header(self, checkpoint):
        index = os.path.join(os.path.dirname(checkpoint[0]), INDEX)
        with open(index) as f:
            weight_map = json.load(f)["weight_map"]
        omitted = os.path.basename(checkpoint[3])
        weight_map = {k: v for k, v in weight_map.items() if v != omitted}
        with open(index, "w") as f:
            json.dump({"weight_map": weight_map}, f)

        kept = filter_safetensors_files_by_weight_name(
            checkpoint, _drafter_unused, INDEX
        )

        assert kept == _filter_by_safe_open(checkpoint, _drafter_unused)

    def test_no_wanted_shard_keeps_them_all(self, checkpoint):
        kept = filter_safetensors_files_by_weight_name(
            checkpoint, lambda name: True, INDEX
        )

        assert kept == checkpoint

    def test_names_by_file_match_safe_open(self, checkpoint):
        for index_file in (INDEX, None):
            names = safetensors_names_by_file(checkpoint, index_file)
            for path in checkpoint:
                with safe_open(path, framework="pt") as f:
                    assert sorted(names[path]) == sorted(f.keys())  # noqa: SIM118

    def test_no_file_is_mapped(self, checkpoint, monkeypatch):
        def refuse(*args, **kwargs):
            raise AssertionError("a shard was mapped to list its names")

        monkeypatch.setattr(direct_read.mmap, "mmap", refuse)
        for index_file in (INDEX, None):
            safetensors_names_by_file(checkpoint, index_file)


class TestMappedTensors:
    DTYPES = [torch.float32, torch.bfloat16, torch.float16, torch.int8, torch.uint8]

    @pytest.mark.parametrize("map_min_bytes", [0, 1 << 40])
    def test_tensors_equal_safe_open(self, tmp_path, map_min_bytes):
        tensors = {
            f"t{i}": torch.randn(7, 3 + i).to(dtype)
            for i, dtype in enumerate(self.DTYPES)
        }
        tensors["empty"] = torch.empty(0, 4)
        path = str(tmp_path / "model.safetensors")
        save_file(tensors, path)

        loaded = dict(mapped_safetensors_tensors(path, map_min_bytes=map_min_bytes))

        assert loaded.keys() == tensors.keys()
        for name, tensor in tensors.items():
            assert loaded[name].dtype == tensor.dtype
            assert torch.equal(loaded[name], tensor)

    def test_a_view_outlives_its_mapping(self, tmp_path):
        expected = torch.arange(1 << 16, dtype=torch.int32)
        path = str(tmp_path / "model.safetensors")
        save_file({"t": expected}, path)

        ((_, tensor),) = mapped_safetensors_tensors(path, map_min_bytes=0)
        import gc

        gc.collect()

        assert torch.equal(tensor, expected)

    def test_selected_names_only(self, tmp_path):
        path = str(tmp_path / "model.safetensors")
        save_file({"a": torch.ones(2), "b": torch.zeros(3)}, path)

        loaded = mapped_safetensors_tensors(path, ["b"])

        assert [name for name, _ in loaded] == ["b"]

    def test_an_engram_shard_comes_through_the_lazy_iterator(self, tmp_path):
        tensors = {
            "layers.3.engram.embed.weight": torch.randint(
                0, 255, (256, 1024), dtype=torch.uint8
            ),
            "layers.3.engram.embed.scale": torch.randn(256),
        }
        path = str(tmp_path / "model-00002-of-00002.safetensors")
        save_file(tensors, path)

        loaded = dict(safetensors_weights_iterator([path], use_tqdm_on_load=False))

        assert loaded.keys() == tensors.keys()
        for name, tensor in tensors.items():
            assert torch.equal(loaded[name], tensor)


def _sequential_read(fd, target, offset):
    done = 0
    while done < len(target):
        got = os.preadv(fd, [target[done:]], offset + done)
        if got <= 0:
            return False
        done += got
    return True


class TestConcurrentRead:
    @pytest.mark.parametrize(
        ("nbytes", "parts"),
        [(0, 8), (1, 8), (100, 1), (100, 8), (1000, 3), (4096 * 7 + 5, 4)],
    )
    def test_ranges_cover_the_span_once(self, nbytes, parts, monkeypatch):
        monkeypatch.setattr(direct_read, "READ_SPLIT_BYTES", 64)

        ranges = read_ranges(nbytes, parts)

        assert len(ranges) <= parts
        assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))
        if nbytes:
            assert ranges[0][0] == 0 and ranges[-1][1] == nbytes
            assert all(start % 64 == 0 for start, _ in ranges)

    @pytest.mark.parametrize("parts", [1, 2, 8, 64])
    @pytest.mark.parametrize("offset", [0, 4096, 1237])
    def test_concurrent_read_matches_sequential(
        self, tmp_path, monkeypatch, parts, offset
    ):
        monkeypatch.setattr(direct_read, "READ_SPLIT_BYTES", 4096)
        data = os.urandom(4096 * 37 + 911)
        path = tmp_path / "table.bin"
        path.write_bytes(data)
        size = len(data) - offset
        fd = os.open(path, os.O_RDONLY)
        try:
            sequential = bytearray(size)
            assert _sequential_read(fd, memoryview(sequential), offset)
            concurrent = bytearray(size)

            assert read_concurrently(
                fd, memoryview(concurrent), offset, _sequential_read, parts
            )
        finally:
            os.close(fd)

        assert concurrent == sequential == data[offset:]

    def test_a_failed_range_fails_the_read(self, tmp_path, monkeypatch):
        monkeypatch.setattr(direct_read, "READ_SPLIT_BYTES", 4096)
        path = tmp_path / "table.bin"
        path.write_bytes(bytes(4096 * 8))

        def fails_past_the_first(fd, target, offset):
            return offset == 0

        fd = os.open(path, os.O_RDONLY)
        try:
            assert not read_concurrently(
                fd, memoryview(bytearray(4096 * 8)), 0, fails_past_the_first, 4
            )
        finally:
            os.close(fd)


@pytest.mark.skipif(sys.platform != "linux", reason="direct I/O is Linux-only")
class TestEngramDirectRead:
    """The Engram loader's readers, alone and in concurrent ranges, give the
    file's bytes."""

    @pytest.mark.parametrize("parts", [1, 8])
    @pytest.mark.parametrize("offset", [0, 4096, 1237])
    def test_read_from_file_is_byte_identical(
        self, tmp_path, monkeypatch, parts, offset
    ):
        from vllm.models.deepseek_v41.common import engram

        monkeypatch.setattr(direct_read, "READ_SPLIT_BYTES", 1 << 20)
        monkeypatch.setenv("VLLM_ENGRAM_READ_THREADS", str(parts))
        data = os.urandom((5 << 20) + 4093)
        path = tmp_path / "table.bin"
        path.write_bytes(data)
        destination = torch.zeros(len(data) - offset, dtype=torch.uint8)

        if not engram._read_from_file(destination, str(path), offset):
            pytest.skip("the filesystem takes no direct reads")

        assert destination.numpy().tobytes() == data[offset:]

    @pytest.mark.parametrize("reader", ["_read_unaligned", "_read_aligned"])
    def test_each_reader_in_ranges_is_byte_identical(
        self, tmp_path, monkeypatch, reader
    ):
        from vllm.models.deepseek_v41.common import engram

        monkeypatch.setattr(direct_read, "READ_SPLIT_BYTES", 1 << 20)
        data = os.urandom((3 << 20) + 17)
        path = tmp_path / "table.bin"
        path.write_bytes(data)
        offset = 4096
        fd = os.open(path, os.O_RDONLY)
        try:
            one = bytearray(len(data) - offset)
            many = bytearray(len(data) - offset)
            assert getattr(engram, reader)(fd, memoryview(one), offset)
            assert read_concurrently(
                fd, memoryview(many), offset, getattr(engram, reader), 8
            )
        finally:
            os.close(fd)

        assert many == one == data[offset:]
