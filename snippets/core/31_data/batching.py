"""Batching: batch_size, drop_last, shuffle, and batch_size=None

From torch-tour core/31, Datasets and DataLoader. Runs on its own; needs numpy, torch.

Generated from src/torch_tour/core/t31_data.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, default_collate, default_convert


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


def _tolist(value: Any) -> Any:
    return value.tolist() if isinstance(value, torch.Tensor) else value


def batching(
    n: int = 10, batch_size: int = 4, drop_last: bool = False, shuffle: bool = False, seed: int = 0
) -> dict[str, Any]:
    """Automatic batching groups `batch_size` samples and collates them.

    `drop_last` throws away a smaller final batch (useful when a layer such as
    BatchNorm, or a fixed-shape compiled model, dislikes it). `batch_size=None`
    switches batching off: samples come one by one, converted to tensors by
    default_convert but without a batch dimension.
    """
    dataset = Squares(n)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        drop_last=drop_last,
        shuffle=shuffle,
        # A private generator makes the shuffle reproducible without touching
        # the global random state.
        generator=torch.Generator().manual_seed(seed),
    )
    unbatched = DataLoader(dataset, batch_size=None)
    sample = next(iter(unbatched))
    array_sample = default_convert(np.arange(3))
    nested = default_collate([{"a": 1, "b": (2.0, "x")}, {"a": 3, "b": (4.0, "y")}])
    return {
        "indices per batch": [b[1].sqrt().round().int().tolist() for b in loader],
        "len(loader)": len(loader),
        "batch_size=None: first sample x shape": tuple(sample[0].shape),
        "batch_size=None: first sample y": _tolist(sample[1]),
        "default_convert(numpy array)": f"{type(array_sample).__name__} {array_sample.tolist()}",
        # default_collate keeps the structure and batches the leaves:
        # numbers become tensors, strings become lists.
        "default_collate of two dicts": {
            "a": _tolist(nested["a"]),
            "b": [_tolist(v) for v in nested["b"]],
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(batching())
