"""Worker info and seeding

From torch-tour core/31, Datasets and DataLoader. Runs on its own; needs numpy, torch.

Generated from src/torch_tour/core/t31_data.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import multiprocessing
import os
import random
import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, get_worker_info


class WorkerProbe(Dataset):
    """Reports, for every index, which process loaded it and what its random generators gave."""

    def __init__(self, n: int = 8, delay: float = 0.0, slow_index: int = -1) -> None:
        self.n, self.delay, self.slow_index = n, delay, slow_index

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int) -> dict[str, Any]:
        # One deliberately slow item makes workers finish out of order.
        time.sleep(self.delay * (20 if index == self.slow_index else 1))
        info = get_worker_info()
        return {
            "index": index,
            "worker": -1 if info is None else info.id,
            "pid": os.getpid(),
            # The seed is a 64-bit unsigned number; collating it into an int64
            # tensor could overflow, so only its low 32 bits are reported.
            "seed mod 2**32": torch.initial_seed() % 2**32,
            "torch.rand": float(torch.rand(1)),
            # Deliberately NumPy's legacy global generator: it is the state
            # that worker processes inherit and that PyTorch reseeds.
            "numpy.random": float(np.random.rand()),  # noqa: NPY002
            "random.random": random.random(),
        }


def seed_worker(worker_id: int) -> None:
    """A worker_init_fn: seed libraries PyTorch does not seed for you.

    PyTorch seeds torch and Python's `random` in worker k with
    base_seed + k, and NumPy's global generator with a value derived from the
    same two numbers. Other libraries with their own global random state need
    the same treatment, and this is the place for it. As an example, `random`
    is reseeded here the way the docs' randomness notes show.
    """
    random.seed(torch.initial_seed() % 2**32)


def _context(name: str) -> Any:
    """The multiprocessing context for DataLoader workers: None means the platform default."""
    return None if name == "default" else multiprocessing.get_context(name)


def _tolist(value: Any) -> Any:
    return value.tolist() if isinstance(value, torch.Tensor) else value


def worker_seeding(num_workers: int = 2, seed: int = 0, context: str = "default") -> dict[str, Any]:
    """What each worker knows about itself, and how its random generators are seeded.

    The DataLoader draws one base seed per epoch from its `generator` (or the
    global generator) and gives worker k the seed base_seed + k for torch and
    Python's `random`, and a seed derived from both for NumPy. Different workers therefore produce
    different random augmentations, and a fixed generator makes the whole
    epoch reproducible.
    """

    def run(seed_value: int) -> list[dict[str, Any]]:
        # A fresh loader per run: the base seed is drawn from `generator`
        # each time an iterator (an epoch) starts.
        loader = DataLoader(
            WorkerProbe(8),
            batch_size=2,
            num_workers=num_workers,
            worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(seed_value),
            multiprocessing_context=_context(context),
        )
        rows = []
        for batch in loader:
            for i in range(len(batch["index"])):
                rows.append({key: _tolist(value[i]) for key, value in batch.items()})
        return rows

    first, again, other = run(seed), run(seed), run(seed + 1)
    columns = ("torch.rand", "numpy.random", "random.random")
    per_worker = {}
    for row in first:
        per_worker.setdefault(row["worker"], row)
    return {
        "rows": [{k: v for k, v in row.items() if k != "pid"} for row in first],
        "seeds of the workers (mod 2**32)": {w: r["seed mod 2**32"] for w, r in per_worker.items()},
        "workers' first draws differ": len({r["torch.rand"] for r in per_worker.values()})
        == len(per_worker),
        "same generator seed: same numbers": all(
            a[c] == b[c] for a, b in zip(first, again, strict=True) for c in columns
        ),
        "other generator seed: other numbers": any(
            a[c] != b[c] for a, b in zip(first, other, strict=True) for c in columns
        ),
        "start method used": context
        if context != "default"
        else multiprocessing.get_start_method(allow_none=True) or "platform default",
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(worker_seeding())
