"""Ready-made datasets: Tensor, Stack, Concat, Chain, Subset, random_split

From torch-tour core/31, Datasets and DataLoader. Runs on its own; needs torch.

Generated from src/torch_tour/core/t31_data.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch
from torch.utils.data import (
    ChainDataset,
    ConcatDataset,
    Dataset,
    IterableDataset,
    StackDataset,
    Subset,
    TensorDataset,
    get_worker_info,
    random_split,
)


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


class CountStream(IterableDataset):
    """Iterable-style: yields the integers start..end-1 as dicts, with the worker that made them.

    With `shard=False` every worker runs the whole loop, which is the classic
    duplication bug. With `shard=True` each worker takes every
    num_workers-th number, starting at its own id.
    """

    def __init__(self, start: int = 0, end: int = 12, shard: bool = True) -> None:
        self.start, self.end, self.shard = start, end, shard

    def __iter__(self) -> Iterator[dict[str, int]]:
        info = get_worker_info()
        # None in the main process (num_workers=0); a WorkerInfo in a worker,
        # where `dataset` is this worker's own copy of the dataset object.
        worker = info.id if info is not None else -1
        step = info.num_workers if (info is not None and self.shard) else 1
        first = self.start + (info.id if (info is not None and self.shard) else 0)
        for value in range(first, self.end, step):
            yield {"value": value, "worker": worker}


def _tolist(value: Any) -> Any:
    return value.tolist() if isinstance(value, torch.Tensor) else value


def dataset_tools(seed: int = 0) -> dict[str, Any]:
    """Combine and split datasets without writing a class.

    These wrappers only store references and index arithmetic; no sample is
    copied until it is asked for.
    """
    x = torch.arange(10.0).reshape(5, 2)
    y = torch.tensor([0, 1, 0, 1, 1])
    tensors = TensorDataset(x, y)
    # StackDataset zips datasets of equal length, as a tuple or as a dict.
    stacked_tuple = StackDataset(tensors, Squares(5))
    stacked_dict = StackDataset(features=tensors, squares=Squares(5))
    # ConcatDataset (also written a + b) chains map-style datasets end to end.
    concat = ConcatDataset([Squares(3), Squares(4)])
    plus = Squares(3) + Squares(4)
    # ChainDataset is the same for iterable datasets.
    chain = ChainDataset([CountStream(0, 3), CountStream(100, 102)])
    subset = Subset(Squares(10), indices=[9, 0, 5])
    g = torch.Generator().manual_seed(seed)
    by_length = random_split(Squares(10), [7, 3], generator=g)
    # Fractions must sum to 1. Each part gets the floor of its share and the
    # leftover items go one each to the parts in order: 10 items at
    # 0.25 / 0.25 / 0.5 give 3 / 2 / 5.
    by_fraction = random_split(Squares(10), [0.25, 0.25, 0.5], generator=g)
    return {
        "TensorDataset[1]": [_tolist(v) for v in tensors[1]],
        "StackDataset(tuple)[1]": str(stacked_tuple[1]),
        "StackDataset(dict)[1] keys": list(stacked_dict[1]),
        "ConcatDataset lengths": (len(concat), concat.cumulative_sizes),
        "ConcatDataset[3] is Squares(4)[0]": concat[3][1] == 0,
        "a + b is a ConcatDataset": isinstance(plus, ConcatDataset),
        "ChainDataset values": [item["value"] for item in chain],
        "Subset(indices=[9, 0, 5]) squares": [subset[i][1] for i in range(len(subset))],
        "random_split([7, 3]) sizes": [len(part) for part in by_length],
        "random_split([7, 3]) first indices": sorted(by_length[1].indices),
        "random_split([0.25, 0.25, 0.5]) sizes": [len(part) for part in by_fraction],
        "parts are Subsets of the original": all(isinstance(p, Subset) for p in by_length),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(dataset_tools())
