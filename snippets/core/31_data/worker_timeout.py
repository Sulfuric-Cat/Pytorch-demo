"""timeout: give up on a stuck worker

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


def worker_timeout(timeout: float = 0.2, sample_seconds: float = 0.6) -> dict[str, Any]:
    """With `timeout` > 0 the DataLoader raises if a batch takes longer than that.

    Without it (the default, 0) a worker stuck on a network read or a
    deadlock makes training hang silently. The error only stops waiting: the
    worker still finishes its sample before it can be shut down.
    """
    loader = DataLoader(
        WorkerProbe(2, delay=sample_seconds), batch_size=1, num_workers=1, timeout=timeout
    )
    batches = iter(loader)
    start = time.perf_counter()
    try:
        next(batches)
        message = "no error"
    except RuntimeError as err:
        message = str(err).splitlines()[0]
    raised_after = time.perf_counter() - start
    # Deleting the iterator shuts the worker down, which waits for its sample.
    del batches
    return {
        "error": message,
        "raised after (s, reported only)": raised_after,
        "worker shut down after (s, reported only)": time.perf_counter() - start,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(worker_timeout())
