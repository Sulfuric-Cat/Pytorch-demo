"""Throughput against num_workers

From torch-tour core/31, Datasets and DataLoader. Runs on its own; needs torch.

Generated from src/torch_tour/core/t31_data.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import os
import time
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset


class SlowSquares(Dataset):
    """Squares that take `delay` seconds each, like images decoded from disk."""

    def __init__(self, n: int = 64, delay: float = 0.005) -> None:
        self.n, self.delay = n, delay

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int) -> torch.Tensor:
        time.sleep(self.delay)
        return torch.full((16,), float(index * index))


def throughput(
    items: int = 128, delay: float = 0.005, max_workers: int = 2, batch_size: int = 16
) -> dict[str, Any]:
    """Batches per second from a dataset that sleeps `delay` seconds per sample.

    The sleep stands in for reading and decoding a file, which waits rather
    than computes, so workers help even on a busy CPU. Starting the workers is
    part of the measured time: for a small dataset it can cancel the gain.
    The numbers are reported, not promised.
    """
    rows = []
    # Each setting gets a fresh DataLoader, so worker start-up is included.
    for workers in range(max_workers + 1):
        loader = DataLoader(SlowSquares(items, delay), batch_size=batch_size, num_workers=workers)
        start = time.perf_counter()
        batches = sum(1 for _ in loader)
        seconds = time.perf_counter() - start
        rows.append(
            {
                "num_workers": workers,
                "seconds": seconds,
                "batches per second": batches / seconds,
                "lower bound with perfect overlap (s)": items * delay / max(workers, 1),
            }
        )
    return {"rows": rows, "cpu count": os.cpu_count()}


if __name__ == "__main__":
    from pprint import pprint

    pprint(throughput())
