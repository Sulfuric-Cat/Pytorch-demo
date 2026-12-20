"""Growing a dataset on disk with append_memmap

From torch-tour tensordict/04, Memory-mapped storage and import/export. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t04_storage.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import tempfile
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


def appending(chunks: int = 3, rows: int = 10) -> dict[str, Any]:
    """append_memmap adds rows to every leaf file without loading the existing data.

    Data collection can write each new chunk as it arrives; readers that load
    the directory afterwards see the new number of rows.
    """
    sizes = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "buffer"
        tensordict.save(_dataset(rows), root)
        sizes.append(len(tensordict.load(root)))
        for i in range(1, chunks):
            # One writer at a time: append_memmap is not safe for concurrent writers.
            tensordict.append_memmap(root, _dataset(rows, seed=i))
            sizes.append(len(tensordict.load(root)))
        obs_bytes = (root / "obs.memmap").stat().st_size
    return {"rows after each chunk": sizes, "obs.memmap bytes at the end": obs_bytes}


if __name__ == "__main__":
    from pprint import pprint

    pprint(appending())
