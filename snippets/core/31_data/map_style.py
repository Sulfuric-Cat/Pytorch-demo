"""A map-style Dataset from scratch

From torch-tour core/31, Datasets and DataLoader. Runs on its own; needs torch.

Generated from src/torch_tour/core/t31_data.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset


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


def map_style(n: int = 10, batch_size: int = 4) -> dict[str, Any]:
    """`__len__` and `__getitem__` are the whole contract; the DataLoader adds batching.

    The DataLoader asks a sampler for indices, calls `dataset[i]` for each,
    and collates the samples. A sample that is a tuple becomes a tuple of
    batched tensors, one per field.
    """
    dataset = Squares(n)
    loader = DataLoader(dataset, batch_size=batch_size)
    batches = list(loader)
    first_x, first_y = batches[0]
    return {
        "len(dataset)": len(dataset),
        "dataset[3]": (dataset[3][0].tolist(), dataset[3][1]),
        # Python's fallback iteration protocol calls __getitem__(0, 1, ...)
        # until IndexError, so a map-style dataset is iterable for free.
        "list(dataset) length": len(list(dataset)),
        "len(loader) = ceil(n / batch_size)": len(loader),
        "first batch: x shape": tuple(first_x.shape),
        "first batch: y (ints became a tensor)": first_y.tolist(),
        "batch sizes": [len(b[1]) for b in batches],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(map_style())
