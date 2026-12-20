"""MemoryMappedTensor: a tensor whose bytes live in a file

From torch-tour tensordict/04, Memory-mapped storage and import/export. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t04_storage.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import tensordict
import torch


def memory_mapped_tensor(n: int = 6, value: float = 42.0) -> dict[str, Any]:
    """A MemoryMappedTensor is an ordinary tensor backed by a file mapping.

    Two mappings of the same file see each other's writes: that is how
    processes share data without copying. Without a filename the data lives
    in anonymous memory instead, and asking for the filename raises.
    """
    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "values.memmap"
        first = tensordict.MemoryMappedTensor.from_tensor(torch.arange(float(n)), filename=path)
        # A second, independent mapping of the same file, as another process
        # would open it: it needs the dtype and shape, which the raw file lacks.
        second = tensordict.MemoryMappedTensor.from_filename(
            path, dtype=torch.float32, shape=torch.Size([n])
        )
        first[0] = value
        out["type"] = type(first).__name__
        out["file name"] = Path(first.filename).name
        out["file size (bytes)"] = path.stat().st_size
        out["second mapping sees the write"] = float(second[0])
        # Views stay memory-mapped; results of computations are plain tensors.
        out["type(first[1:3]), type(first + 1)"] = (
            type(first[1:3]).__name__,
            type(first + 1).__name__,
        )
        out["empty((2, 3), int64) with a file"] = list(
            tensordict.MemoryMappedTensor.empty(
                (2, 3), dtype=torch.int64, filename=Path(tmp) / "e.memmap"
            ).shape
        )
        del first, second
    anonymous = tensordict.MemoryMappedTensor.zeros(3)
    try:
        _ = anonymous.filename
    except RuntimeError as err:
        out["zeros(3).filename"] = f"RuntimeError: {err}"
    out["ones(2), full(2, fill_value=7)"] = (
        tensordict.MemoryMappedTensor.ones(2).tolist(),
        tensordict.MemoryMappedTensor.full(2, fill_value=7.0).tolist(),
    )
    out["zeros_like(arange(4)).shape"] = list(
        tensordict.MemoryMappedTensor.zeros_like(torch.arange(4.0)).shape
    )
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(memory_mapped_tensor())
