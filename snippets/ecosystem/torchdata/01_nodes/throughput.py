"""Throughput: DataLoader workers versus ParallelMapper threads

From torch-tour torchdata/01, torchdata.nodes. Runs on its own; needs torch, torchdata.

Generated from src/torch_tour/ecosystem/torchdata/t01_nodes.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import time
from typing import Any

import torch
import torchdata.nodes as tn
from torch.utils.data import DataLoader, Dataset, default_collate


class SlowSquares(Dataset):
    """Item i is {"x": i, "x2": i * i}, after `delay` seconds, like a file read."""

    def __init__(self, n: int = 32, delay: float = 0.0) -> None:
        self.n, self.delay = n, delay

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if self.delay:
            time.sleep(self.delay)
        return {"x": torch.tensor(index), "x2": torch.tensor(index * index)}


def throughput(items: int = 64, delay: float = 0.01, max_workers: int = 4) -> dict[str, Any]:
    """Items per second for a dataset whose reads wait `delay` seconds (like disk or network).

    Each loader runs two epochs. The first includes start-up: DataLoader
    workers are new processes (spawn here), threads start at once. The
    second shows the steady state, with persistent_workers=True keeping the
    DataLoader's processes alive between epochs. Threads suffice here
    because sleeping releases the GIL. Timings on a shared machine are
    noisy: compare trends, not single numbers.
    """
    dataset = SlowSquares(items, delay)
    rows = []
    for workers in sorted({0, max_workers // 2, max_workers}):
        loader = DataLoader(
            dataset,
            batch_size=8,
            num_workers=workers,
            multiprocessing_context="spawn" if workers else None,
            persistent_workers=workers > 0,
        )
        # num_workers=0 maps in the calling thread, like DataLoader's num_workers=0.
        node = tn.ParallelMapper(
            tn.IterableWrapper(range(items)),
            dataset.__getitem__,
            num_workers=workers,
            method="thread",
        )
        nodes = tn.Loader(tn.Mapper(tn.Batcher(node, 8, drop_last=False), default_collate))
        row: dict[str, Any] = {"workers": workers}
        for name, iterable in (("DataLoader", loader), ("nodes (threads)", nodes)):
            for epoch in (1, 2):
                start = time.perf_counter()
                for _ in iterable:
                    pass
                row[f"{name} epoch {epoch} items/s"] = round(
                    items / (time.perf_counter() - start), 1
                )
        rows.append(row)
        del loader  # shuts the persistent worker processes down
    return {"rows": rows, "items": items, "seconds per item": delay}


if __name__ == "__main__":
    from pprint import pprint

    pprint(throughput())
