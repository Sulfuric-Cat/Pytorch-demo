"""One-file archives (.tdz)

From torch-tour tensordict/04, Memory-mapped storage and import/export. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t04_storage.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path
from typing import Any

import tensordict
import torch


def _dataset(rows: int = 100, features: int = 8, seed: int = 0) -> Any:
    g = torch.Generator().manual_seed(seed)
    td = tensordict.TensorDict(
        obs=torch.randn(rows, features, generator=g),
        action=torch.randint(0, 4, (rows,), generator=g),
        episode={"step": torch.arange(rows), "done": torch.zeros(rows, dtype=torch.bool)},
        batch_size=[rows],
    )
    td["env_name"] = "CartPole"
    return td


def _files(root: Path) -> dict[str, int]:
    """Every file under `root` with its size, keyed by its path relative to `root`."""
    return {
        p.relative_to(root).as_posix(): p.stat().st_size
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def archives(rows: int = 100) -> dict[str, Any]:
    """A prefix ending in ".tdz" writes one zip file instead of a directory.

    The payloads are stored uncompressed and aligned, so loading still
    memory-maps them. A single file is easier to copy and upload; the
    directory form is easier to append to. In-place writes through an "r+"
    mapping leave the zip's CRC checksums stale until
    refresh_archive_checksums recomputes them.
    """
    td = _dataset(rows)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        td.save(tmp_path / "data.tdz")
        td.save(tmp_path / "data")
        out: dict[str, Any] = {
            "is_memmap_archive(.tdz), (dir)": (
                tensordict.is_memmap_archive(tmp_path / "data.tdz"),
                tensordict.is_memmap_archive(tmp_path / "data"),
            ),
            "archive bytes": (tmp_path / "data.tdz").stat().st_size,
            "directory bytes": sum(_files(tmp_path / "data").values()),
            "zip entries": sorted(zipfile.ZipFile(tmp_path / "data.tdz").namelist()),
        }
        loaded = tensordict.TensorDict.load_memmap(tmp_path / "data.tdz")
        out["loaded from archive: batch_size"] = list(loaded.batch_size)
        unpacked = tensordict.unpack_memmap(tmp_path / "data.tdz", tmp_path / "unpacked")
        out["unpack_memmap gives the directory"] = sorted(_files(unpacked)) == sorted(
            _files(tmp_path / "data")
        )
        repacked = tensordict.pack_memmap(tmp_path / "data", tmp_path / "repacked.tdz")
        out["pack_memmap(dir) -> archive"] = tensordict.is_memmap_archive(repacked)
        # An archive maps read-only by default; "r+" writes into the zip in place.
        writable = tensordict.TensorDict.load_memmap(tmp_path / "data.tdz", mode="r+")
        writable["obs"].add_(1)
        del writable, loaded
        with zipfile.ZipFile(tmp_path / "data.tdz") as zf:
            out["zip testzip() after an r+ write"] = zf.testzip()
        tensordict.refresh_archive_checksums(tmp_path / "data.tdz")
        with zipfile.ZipFile(tmp_path / "data.tdz") as zf:
            out["after refresh_archive_checksums"] = zf.testzip()
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(archives())
