"""memmap a tensordict, then load it lazily

From torch-tour tensordict/04, Memory-mapped storage and import/export. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t04_storage.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import logging
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import tensordict
import tensordict.utils as td_utils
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


@contextlib.contextmanager
def _captured_tensordict_log() -> Iterator[list[str]]:
    """Collect what tensordict logs (at INFO) instead of letting it print to stderr.

    The "tensordict" logger has its own stderr handler. It is swapped for a
    collecting one and restored on exit, so no global logging state leaks.
    """
    lines: list[str] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            lines.append(record.getMessage())

    logger = logging.getLogger("tensordict")
    saved_handlers, saved_level = logger.handlers[:], logger.level
    logger.handlers = [_Collect()]
    logger.setLevel(logging.INFO)
    try:
        yield lines
    finally:
        logger.handlers = saved_handlers
        logger.setLevel(saved_level)


def memmap_directory(rows: int = 100, features: int = 8) -> dict[str, Any]:
    """td.memmap(prefix) writes one file per leaf plus a meta.json per level.

    The directory mirrors the nesting of keys, so a nested tensordict is a
    subdirectory and can be loaded on its own (subpath). Loading onto the
    "meta" device reads no data at all: useful to inspect a large dataset's
    structure. Non-tensor entries are stored in their own meta.json.
    """
    td = _dataset(rows, features)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "dataset"
        mapped = td.memmap(root)
        with _captured_tensordict_log() as logged:
            tree = td_utils.print_directory_tree(str(root), display_metadata=True)
        loaded = tensordict.TensorDict.load_memmap(root)
        out: dict[str, Any] = {
            "files": _files(root),
            "print_directory_tree": tree,
            "tree lines also logged": len(logged),
            "memmap(): type of a leaf": type(mapped["obs"]).__name__,
            # memmap() returns a locked, memory-mapped tensordict.
            "is_memmap(), is_locked": (mapped.is_memmap(), mapped.is_locked),
            "saved_path": Path(mapped.saved_path).name,
            "load_memmap(): leaf type": type(loaded["obs"]).__name__,
            # A loaded tensordict is not locked, so new keys would live in RAM:
            # it does not count as memory-mapped.
            "load_memmap().is_memmap()": loaded.is_memmap(),
            "round trip equal": bool((loaded.exclude("env_name") == td.exclude("env_name")).all()),
            "non-tensor entry": loaded["env_name"],
            'load(subpath="episode")': repr(tensordict.load(root, subpath="episode")),
            'load_memmap(device="meta")': repr(
                tensordict.load_memmap(root, device="meta").select("obs")
            ),
        }
        # memmap_like writes files of the right size and dtype, but no data.
        like = td.memmap_like(Path(tmp) / "empty")
        out["memmap_like: obs is all zeros"] = bool((like["obs"] == 0).all())
        # memmap_ converts in place: the same tensordict, now file-backed.
        inplace = td.clone()
        inplace.memmap_(Path(tmp) / "inplace")
        out["memmap_ in place: leaf type"] = type(inplace["obs"]).__name__
        # tensordict.memmap and tensordict.save are the same function forms.
        out["tensordict.memmap(td, p), tensordict.save(td, p) return"] = (
            type(tensordict.memmap(td, Path(tmp) / "fn")).__name__,
            type(tensordict.save(td, Path(tmp) / "fn2")).__name__,
        )
        del mapped, loaded, like, inplace
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(memmap_directory())
