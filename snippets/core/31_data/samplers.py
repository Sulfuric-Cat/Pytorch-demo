"""Samplers: the order of indices

From torch-tour core/31, Datasets and DataLoader. Runs on its own; needs torch.

Generated from src/torch_tour/core/t31_data.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import (
    BatchSampler,
    DataLoader,
    Dataset,
    RandomSampler,
    SequentialSampler,
    SubsetRandomSampler,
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


def samplers(n: int = 10, batch_size: int = 4, seed: int = 0) -> dict[str, Any]:
    """A sampler yields indices (or, as a batch sampler, lists of indices).

    `shuffle=True` is shorthand for a RandomSampler; `batch_size` wraps the
    sampler in a BatchSampler. Passing samplers explicitly gives control the
    shorthands do not: drawing with replacement, a subset, or custom orders.
    """
    data = Squares(n)

    def g() -> torch.Generator:
        return torch.Generator().manual_seed(seed)

    sequential = SequentialSampler(data)
    random_order = RandomSampler(data, generator=g())
    # With replacement an index can repeat; num_samples may exceed len(data).
    with_replacement = RandomSampler(data, replacement=True, num_samples=n, generator=g())
    subset = SubsetRandomSampler([0, 2, 4, 6, 8], generator=g())
    batches = BatchSampler(sequential, batch_size=batch_size, drop_last=False)
    loader = DataLoader(data, batch_sampler=BatchSampler(random_order, batch_size, drop_last=True))
    draws = list(with_replacement)
    return {
        "SequentialSampler": list(sequential),
        "RandomSampler": list(random_order),
        "RandomSampler(replacement=True)": draws,
        "repeated indices with replacement": n - len(set(draws)),
        "SubsetRandomSampler([0, 2, 4, 6, 8])": list(subset),
        "BatchSampler(sequential)": list(batches),
        # batch_sampler= replaces batch_size, shuffle, sampler and drop_last.
        "DataLoader(batch_sampler=...) indices": [
            b[1].sqrt().round().int().tolist() for b in loader
        ],
        "RandomSampler is reshuffled each epoch": list(random_order) != list(random_order),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(samplers())
