"""Checkpointing mid-epoch with state_dict

From torch-tour torchdata/01, torchdata.nodes. Runs on its own; needs torch, torchdata.

Generated from src/torch_tour/ecosystem/torchdata/t01_nodes.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchdata.nodes as tn
from torch.utils.data import RandomSampler


def square(x: int) -> int:
    return x * x


class CountTo:
    """An iterable that is Stateful: it can report and restore how far it got.

    IterableWrapper saves and restores such an object through its own
    state_dict. Without it, IterableWrapper can only resume by restarting the
    iterator and skipping the items already seen.
    """

    def __init__(self, n: int) -> None:
        self.n, self.start, self._restored = n, 0, False

    def __iter__(self) -> Any:
        # Continue from a restored position once; every other epoch starts at 0.
        first = self.start if self._restored else 0
        self._restored = False
        for i in range(first, self.n):
            self.start = i + 1
            yield i

    def state_dict(self) -> dict[str, int]:
        return {"start": self.start}

    def load_state_dict(self, state_dict: dict[str, int]) -> None:
        self.start, self._restored = state_dict["start"], True


def _pipeline(n: int, batch_size: int, workers: int, seed: int) -> Any:
    """A pipeline with randomness, parallelism and batching: all must resume exactly."""
    sampler = RandomSampler(range(n), generator=torch.Generator().manual_seed(seed))
    node = tn.SamplerWrapper(sampler)
    node = tn.ParallelMapper(node, square, num_workers=workers, method="thread")
    node = tn.Batcher(node, batch_size=batch_size, drop_last=False)
    return tn.Loader(tn.Prefetcher(node, prefetch_factor=2))


def checkpoint_resume(
    n: int = 24, batch_size: int = 4, stop_after: int = 3, seed: int = 0
) -> dict[str, Any]:
    """Loader.state_dict() captures where every node is; load_state_dict resumes there.

    A new Loader built the same way and given the state produces exactly
    the batches that the interrupted run had left, even with a shuffled
    sampler and parallel threads. The state is a plain nested dict, small
    enough to store in a training checkpoint. A Stateful iterable is saved
    through its own state_dict instead of being fast-forwarded.
    """
    # Two identically built pipelines: one runs straight through, the other is
    # interrupted and its state handed to a third, freshly built one.
    reference = list(_pipeline(n, batch_size, 2, seed))
    loader = _pipeline(n, batch_size, 2, seed)
    it = iter(loader)
    before = [next(it) for _ in range(min(stop_after, len(reference)))]
    state = loader.state_dict()
    resumed_loader = _pipeline(n, batch_size, 2, seed)
    resumed_loader.load_state_dict(state)
    after = list(resumed_loader)

    counting = tn.Loader(tn.IterableWrapper(CountTo(10)))
    cit = iter(counting)
    _ = [next(cit) for _ in range(4)]
    counting_state = counting.state_dict()
    return {
        "uninterrupted run": reference,
        "before the checkpoint": before,
        "after resuming": after,
        "before + after == uninterrupted": before + after == reference,
        "state_dict (abridged)": {k: v for k, v in state.items() if k != "root"},
        "state_dict keys under root": list(state["root"]),
        "isinstance(CountTo(10), Stateful)": isinstance(CountTo(10), tn.Stateful),
        "IterableWrapper(CountTo) state": counting_state,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(checkpoint_resume())
