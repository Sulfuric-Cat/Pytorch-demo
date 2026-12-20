"""Worker lifetime: persistent_workers, prefetch_factor, in_order

From torch-tour core/31, Datasets and DataLoader. Runs on its own; needs numpy, torch.

Generated from src/torch_tour/core/t31_data.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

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


def worker_lifecycle(num_workers: int = 2, delay: float = 0.01) -> dict[str, Any]:
    """The options that control when workers start, how far ahead they load, and in which order.

    - persistent_workers=True keeps the worker processes between epochs;
      otherwise every `iter(loader)` starts new ones (seconds with spawn).
    - prefetch_factor is how many batches each worker loads ahead (default 2
      when there are workers).
    - in_order=False hands out batches as they finish instead of in sampler
      order, so one slow sample does not hold up the rest.
    """
    out: dict[str, Any] = {}
    for persistent in (False, True):
        loader = DataLoader(
            WorkerProbe(4),
            batch_size=2,
            num_workers=num_workers,
            persistent_workers=persistent,
        )
        pids = [sorted({p for b in loader for p in b["pid"].tolist()}) for _epoch in range(2)]
        out[f"persistent_workers={persistent}: same processes in epoch 2"] = pids[0] == pids[1]
        del loader  # shuts the persistent workers down
    out["prefetch_factor default with workers"] = DataLoader(
        WorkerProbe(4), num_workers=num_workers
    ).prefetch_factor
    out["prefetch_factor with num_workers=0"] = DataLoader(WorkerProbe(4)).prefetch_factor

    for in_order in (True, False):
        loader = DataLoader(
            # Index 0 takes 20 times longer than the others.
            WorkerProbe(6, delay=delay, slow_index=0),
            batch_size=1,
            num_workers=num_workers,
            in_order=in_order,
        )
        out[f"in_order={in_order}: arrival order"] = [int(b["index"]) for b in loader]

    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(worker_lifecycle())
