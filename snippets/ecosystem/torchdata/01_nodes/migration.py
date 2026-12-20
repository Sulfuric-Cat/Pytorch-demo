"""From torch.utils.data to nodes, side by side

From torch-tour torchdata/01, torchdata.nodes. Runs on its own; needs torch, torchdata.

Generated from src/torch_tour/ecosystem/torchdata/t01_nodes.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import time
from typing import Any

import torch
import torchdata.nodes as tn
from torch.utils.data import DataLoader, Dataset, RandomSampler, default_collate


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


def migration(n: int = 12, batch_size: int = 4, seed: int = 0) -> dict[str, Any]:
    """The same shuffled, batched, collated stream from a DataLoader and from nodes.

    DataLoader(dataset, batch_size, shuffle=True, generator=g) is a
    RandomSampler, a fetch per index, batching, collation and (with
    workers) parallelism and prefetching. Spelled out as nodes, each step is
    a separate, replaceable, checkpointable piece. To compare orders, the
    DataLoader gets the sampler itself: with shuffle=True and generator=g it
    first draws a seed for its workers from g, so its RandomSampler would see
    g one draw later than the one built here.
    """
    dataset = SlowSquares(n)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=RandomSampler(dataset, generator=torch.Generator().manual_seed(seed)),
        # A separate generator for the workers' base seed keeps the global RNG untouched.
        generator=torch.Generator().manual_seed(seed + 1),
    )
    old = [b["x"].tolist() for b in loader]

    sampler = RandomSampler(dataset, generator=torch.Generator().manual_seed(seed))
    node = tn.SamplerWrapper(sampler)
    node = tn.ParallelMapper(node, dataset.__getitem__, num_workers=2, method="thread")
    node = tn.Batcher(node, batch_size=batch_size, drop_last=False)
    node = tn.Mapper(node, default_collate)
    node = tn.Prefetcher(node, prefetch_factor=2)
    new = [b["x"].tolist() for b in tn.Loader(node)]
    return {
        "DataLoader batches": old,
        "nodes batches": new,
        "identical": old == new,
        "nodes stages": [
            "SamplerWrapper(RandomSampler)",
            "ParallelMapper(dataset[i])",
            "Batcher",
            "Mapper(default_collate)",
            "Prefetcher",
            "Loader",
        ],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(migration())
