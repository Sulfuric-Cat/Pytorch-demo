"""A drop-in replacement for DataLoader

From torch-tour torchdata/02, StatefulDataLoader. Runs on its own; needs torch, torchdata.

Generated from src/torch_tour/ecosystem/torchdata/t02_stateful_dataloader.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from typing import Any

import torch
import torchdata.stateful_dataloader as sdl
from torch.utils.data import DataLoader, Dataset, RandomSampler


class PlainSquares(Dataset):
    """The same data without state hooks; counts reads in a public attribute only."""

    def __init__(self, n: int = 20) -> None:
        self.n, self.reads = n, 0

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int) -> int:
        self.reads += 1
        return index


def _summary(state: Any) -> Any:
    """The state dict with the sampler's raw generator state replaced by its size."""
    if isinstance(state, dict):
        return {k: _summary(v) for k, v in state.items()}
    if isinstance(state, torch.Tensor):
        return f"<{state.numel()}-byte generator state>"
    return state


def drop_in(n: int = 10, batch_size: int = 4, seed: int = 0) -> dict[str, Any]:
    """Same arguments, same batches; only state_dict and load_state_dict are new.

    Given the same sampler, both loaders return the same batches. One
    difference shows with shuffle=True and generator=g: a plain DataLoader
    draws a base seed for its workers from g before the sampler's first draw,
    even with num_workers=0, and the StatefulDataLoader of torchdata 0.11 in
    the main process does not, so the two shuffles differ. A plain DataLoader
    has no state_dict method at all.
    """
    dataset = PlainSquares(n)

    def sampler() -> RandomSampler:
        return RandomSampler(dataset, generator=torch.Generator().manual_seed(seed))

    def shuffled(cls: Any) -> list:
        loader = cls(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )
        return [b.tolist() for b in loader]

    with warnings.catch_warnings():
        # See _loader: a library-internal deprecation warning.
        warnings.filterwarnings("ignore", message=".*set_vital.*", category=UserWarning)
        stateful = sdl.StatefulDataLoader(dataset, batch_size=batch_size, sampler=sampler())
        a = [b.tolist() for b in DataLoader(dataset, batch_size=batch_size, sampler=sampler())]
        b = [b.tolist() for b in stateful]
        shuffle_plain, shuffle_stateful = shuffled(DataLoader), shuffled(sdl.StatefulDataLoader)
    return {
        "DataLoader(sampler=...)": a,
        "StatefulDataLoader(sampler=...)": b,
        "identical with the same sampler": a == b,
        "shuffle=True, generator=g: DataLoader": shuffle_plain,
        "shuffle=True, generator=g: StatefulDataLoader": shuffle_stateful,
        "RandomSampler(generator=g) order": list(sampler()),
        "isinstance(stateful, DataLoader)": isinstance(stateful, DataLoader),
        "DataLoader has state_dict": hasattr(DataLoader(dataset), "state_dict"),
        "state_dict() after a full epoch": _summary(stateful.state_dict()),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(drop_in())
