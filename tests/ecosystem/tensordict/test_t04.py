"""Check that tensordict/04 shows what it claims about memory-mapped storage and exports."""

from __future__ import annotations

import importlib.util

import pytest

pytest.importorskip("tensordict")

from torch_tour.ecosystem.tensordict import t04_storage as topic
from torch_tour.env import Unavailable


def test_two_mappings_share_the_file():
    out = topic.memory_mapped_tensor(n=4, value=-3.0)
    assert out["second mapping sees the write"] == -3.0
    assert out["file size (bytes)"] == 4 * 4
    assert out["type(first[1:3]), type(first + 1)"] == ("MemoryMappedTensor", "Tensor")
    assert out["zeros(3).filename"].startswith("RuntimeError")


def test_memmap_directory_layout():
    out = topic.memmap_directory(rows=10, features=3)
    files = out["files"]
    assert files["obs.memmap"] == 10 * 3 * 4
    assert files["episode/step.memmap"] == 10 * 8
    assert "meta.json" in files and "episode/meta.json" in files
    assert out["is_memmap(), is_locked"] == (True, True)
    assert out["load_memmap().is_memmap()"] is False
    assert out["round trip equal"] and out["non-tensor entry"] == "CartPole"
    assert "device=meta" in out['load_memmap(device="meta")']
    assert "done" in out['load(subpath="episode")'] and "obs" not in out['load(subpath="episode")']


@pytest.mark.parametrize(("mode", "disk"), [("r", 0.0), ("r+", 1.0)])
def test_mapping_modes(mode, disk):
    out = topic.mapping_modes(mode=mode)
    assert out["after add_(1) in this process"] == [1.0] * 5
    assert out["file content"] == [disk] * 5


def test_append_grows_rows():
    out = topic.appending(chunks=3, rows=4)
    assert out["rows after each chunk"] == [4, 8, 12]
    assert out["obs.memmap bytes at the end"] == 12 * 8 * 4


def test_archives():
    out = topic.archives(rows=10)
    assert out["is_memmap_archive(.tdz), (dir)"] == (True, False)
    assert out["unpack_memmap gives the directory"] and out["pack_memmap(dir) -> archive"]
    assert out["zip testzip() after an r+ write"] == "obs.memmap"
    assert out["after refresh_archive_checksums"] is None


def test_consolidation():
    out = topic.consolidation(leaves=20, rows=8)
    assert out["is_consolidated() before / after"] == (False, True)
    assert out["leaves share one storage"] and out["consolidated is locked"]
    assert out["from_consolidated(file) equals the original"]


@pytest.mark.skipif(importlib.util.find_spec("pandas") is None, reason="pandas not installed")
def test_tables_lose_dtypes_in_text_formats():
    out = topic.tables(rows=4)
    assert out["x dtype: original / CSV / JSON"] == (
        "torch.float32",
        "torch.float64",
        "torch.int64",
    )
    assert out["CSV text"][0] == "x,label,name"
    assert out["to_pandas() of a nested tensordict"].startswith("ValueError")
    assert out["to_pandas(separator='.') columns"] == ["a.b"]


def test_other_backends_skip_or_round_trip():
    packages = ("h5py", "zarr", "pyarrow", "safetensors")
    if not any(importlib.util.find_spec(p) for p in packages):
        with pytest.raises(Unavailable, match="h5py"):
            topic.other_backends()
    else:
        out = topic.other_backends()
        for fmt, result in out.items():
            if fmt != "not installed":
                assert isinstance(result, dict) and result["round trip equal"], fmt
