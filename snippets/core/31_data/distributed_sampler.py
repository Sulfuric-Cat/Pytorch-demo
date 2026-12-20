"""DistributedSampler: each process its own share

From torch-tour core/31, Datasets and DataLoader. Runs on its own; needs torch.

Generated from src/torch_tour/core/t31_data.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch.utils.data import Dataset
from torch.utils.data.distributed import DistributedSampler


class Squares(Dataset):
    """Map-style: sample i is (i as a float tensor, i squared as an int)."""

    def __init__(self, n: int = 10) -> None:
        self.n = n

    def __len__(self) -> int:
        # len() lets samplers know which indices exist.
        return self.n

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        if not 0 <= index < self.n:
            # IndexError (not any other error) is what ends a plain
            # `for sample in dataset` loop, which falls back to __getitem__.
            raise IndexError(index)
        return torch.tensor([float(index)]), index * index


def distributed_sampler(
    n: int = 10, num_replicas: int = 3, epoch: int = 0, shuffle: bool = True
) -> dict[str, Any]:
    """How the data is split between the processes of a data-parallel job.

    Each rank gets every num_replicas-th index of one shared (shuffled)
    order. The order depends on seed + epoch, so every rank must call
    `set_epoch` at the start of each epoch, or every epoch repeats one order. Passing
    `num_replicas` and `rank` explicitly lets this run without starting
    torch.distributed; core/44 uses it in a real DistributedDataParallel job.
    """
    data = Squares(n)
    shares = {}
    for rank in range(num_replicas):
        sampler = DistributedSampler(data, num_replicas=num_replicas, rank=rank, shuffle=shuffle)
        sampler.set_epoch(epoch)
        shares[f"rank {rank}"] = list(sampler)
    everything = [i for share in shares.values() for i in share]
    return {
        **shares,
        # Ranks must see the same number of batches, so the order is padded
        # by repeating its first indices (unless drop_last=True).
        "total indices handed out": len(everything),
        "repeated to even out": len(everything) - len(set(everything)),
        "per rank": math.ceil(n / num_replicas),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(distributed_sampler())
