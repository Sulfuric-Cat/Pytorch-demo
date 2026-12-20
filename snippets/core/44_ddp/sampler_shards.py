"""DistributedSampler: which rank sees which sample

From torch-tour core/44, DistributedDataParallel. Runs on its own; needs torch.

Generated from src/torch_tour/core/t44_ddp.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import TensorDataset
from torch.utils.data.distributed import DistributedSampler


def sampler_shards(
    world_size: int = 2,
    dataset_size: int = 9,
    epochs: int = 2,
    shuffle: bool = True,
    drop_last: bool = False,
    call_set_epoch: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """The indices each rank draws in each epoch.

    The sampler needs no process group when `num_replicas` and `rank` are given,
    so all ranks can be simulated right here.
    """
    dataset = TensorDataset(torch.arange(dataset_size))
    per_epoch: list[list[list[int]]] = []
    for epoch in range(epochs):
        shards = []
        for rank in range(world_size):
            sampler = DistributedSampler(
                dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=shuffle,
                seed=seed,
                drop_last=drop_last,
            )
            if call_set_epoch:
                # The permutation is seeded with seed + epoch. Without this call
                # every epoch replays the order of epoch 0, on every rank.
                sampler.set_epoch(epoch)
            shards.append(list(sampler))
        per_epoch.append(shards)
    first = per_epoch[0]
    drawn = [index for shard in first for index in shard]
    return {
        "epochs": per_epoch,
        "dataset_size": dataset_size,
        "samples per rank": len(first[0]),
        # All ranks must run the same number of steps, so the sampler either
        # repeats a few samples (drop_last=False) or drops the tail (True).
        "repeated in epoch 0": sorted({i for i in drawn if drawn.count(i) > 1}),
        "never drawn in epoch 0": sorted(set(range(dataset_size)) - set(drawn)),
        "epoch 1 differs from epoch 0": epochs > 1 and per_epoch[1] != per_epoch[0],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(sampler_shards())
