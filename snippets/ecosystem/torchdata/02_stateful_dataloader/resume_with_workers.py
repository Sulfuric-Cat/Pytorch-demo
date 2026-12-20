"""Interrupt and resume with worker processes

From torch-tour torchdata/02, StatefulDataLoader. Runs on its own; needs torch, torchdata.

Generated from src/torch_tour/ecosystem/torchdata/t02_stateful_dataloader.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Iterator
from typing import Any

import torch
import torchdata.stateful_dataloader as sdl
from torch.utils.data import Dataset, IterableDataset, Sampler, get_worker_info


class CountingSquares(Dataset):
    """Item i is i; the dataset counts its reads and exposes the count as state.

    StatefulDataLoader calls state_dict() on a dataset that has one (in each
    worker, when there are workers) and load_state_dict() when resuming.
    Here the state is a read counter; in practice it might be a cache, a
    tokenizer buffer or a curriculum stage.
    """

    def __init__(self, n: int = 20) -> None:
        self.n, self.reads = n, 0

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int) -> int:
        self.reads += 1
        return index

    def state_dict(self) -> dict[str, int]:
        return {"reads": self.reads}

    def load_state_dict(self, state_dict: dict[str, int]) -> None:
        self.reads = state_dict["reads"]


class ResumableStream(IterableDataset):
    """An iterable dataset that knows its position and can restart from it.

    Each worker takes every num_workers-th number starting at its id, and
    stores the next one it would produce. Without such a state, resuming an
    iterable dataset means replaying it from the start and skipping.
    """

    def __init__(self, n: int = 20) -> None:
        self.n, self.next_value, self._restored = n, None, False

    def __iter__(self) -> Iterator[int]:
        info = get_worker_info()
        worker, step = (info.id, info.num_workers) if info is not None else (0, 1)
        # Continue from a restored position once; every other epoch starts over.
        start = self.next_value if self._restored and self.next_value is not None else worker
        self._restored = False
        for value in range(start, self.n, step):
            self.next_value = value + step
            yield value

    def state_dict(self) -> dict[str, Any]:
        return {"next_value": self.next_value}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.next_value, self._restored = state_dict["next_value"], True


class EvensFirst(Sampler):
    """Even indices, then odd ones; it records how many it has yielded this epoch.

    A new epoch starts from the beginning, unless load_state_dict has just
    restored a position: then the next epoch continues from there. Resetting
    at the *end* of an epoch instead would be wrong for a checkpoint taken
    right after the last batch, which must resume to an empty remainder, not
    to a whole new epoch.
    """

    def __init__(self, n: int = 20) -> None:
        self.n, self.yielded, self._restored = n, 0, False

    def __len__(self) -> int:
        return self.n

    def __iter__(self) -> Iterator[int]:
        if not self._restored:
            self.yielded = 0
        self._restored = False
        order = [i for i in range(self.n) if i % 2 == 0] + [i for i in range(self.n) if i % 2]
        for index in order[self.yielded :]:
            self.yielded += 1
            yield index

    def state_dict(self) -> dict[str, int]:
        return {"yielded": self.yielded}

    def load_state_dict(self, state_dict: dict[str, int]) -> None:
        self.yielded, self._restored = state_dict["yielded"], True


def _loader(kind: str, n: int, batch_size: int, workers: int, seed: int) -> Any:
    """A StatefulDataLoader over one of the three kinds of source, built identically each time."""
    options: dict[str, Any] = {
        "batch_size": batch_size,
        "num_workers": workers,
        # "spawn" behaves the same on every OS; it is what Windows always uses.
        "multiprocessing_context": "spawn" if workers else None,
    }
    if kind == "map-style, shuffled":
        dataset: Any = CountingSquares(n)
        options |= {"shuffle": True, "generator": torch.Generator().manual_seed(seed)}
    elif kind == "iterable":
        dataset = ResumableStream(n)
    else:
        dataset = CountingSquares(n)
        options["sampler"] = EvensFirst(n)
    with warnings.catch_warnings():
        # torchdata 0.11 calls torch.set_vital, which torch 2.15 deprecates; the
        # warning is about the library's internals, not about this code.
        warnings.filterwarnings("ignore", message=".*set_vital.*", category=UserWarning)
        return sdl.StatefulDataLoader(dataset, **options)


def _interrupt_and_resume(
    kind: str, n: int, batch_size: int, stop_after: int, workers: int, seed: int
) -> dict[str, Any]:
    reference = [b.tolist() for b in _loader(kind, n, batch_size, workers, seed)]
    interrupted = _loader(kind, n, batch_size, workers, seed)
    stop = min(stop_after, len(reference))
    # next() on an explicit iterator: a `for ... break` loop would fetch one
    # batch more than it keeps, and the state would count that batch as used.
    it = iter(interrupted)
    before = [next(it).tolist() for _ in range(stop)]
    # The state describes what has been *returned* so far, not what the
    # workers have already prefetched.
    state = interrupted.state_dict()
    del interrupted
    resumed = _loader(kind, n, batch_size, workers, seed)
    resumed.load_state_dict(state)
    after = [b.tolist() for b in resumed]
    return {
        "kind": kind,
        "uninterrupted": reference,
        "before the checkpoint": before,
        "after resuming": after,
        "before + after == uninterrupted": before + after == reference,
        "state_dict": state,
    }


def _summary(state: Any) -> Any:
    """The state dict with the sampler's raw generator state replaced by its size."""
    if isinstance(state, dict):
        return {k: _summary(v) for k, v in state.items()}
    if isinstance(state, torch.Tensor):
        return f"<{state.numel()}-byte generator state>"
    return state


def resume_with_workers(
    kind: str = "map-style, shuffled",
    workers: int = 2,
    n: int = 20,
    batch_size: int = 3,
    stop_after: int = 3,
    seed: int = 0,
) -> dict[str, Any]:
    """With workers, each worker's dataset copy has its own state, and the order matters too.

    The state records which worker produced the last batch and a snapshot
    of every worker's dataset state, so the resumed workers continue where
    each one was and the round-robin order is kept. Every loader here starts
    new "spawn" processes, which takes a few seconds each.
    """
    start = time.perf_counter()
    # With workers the state is nested: a main snapshot plus one per worker.
    out = _interrupt_and_resume(kind, n, batch_size, stop_after, workers, seed)
    snapshot = out["state_dict"]["_snapshot"]
    out["worker snapshots"] = _summary(snapshot["_worker_snapshots"])
    out["last batch came from worker"] = snapshot["_last_yielded_worker_id"]
    out["state_dict"] = _summary(out["state_dict"])
    out["seconds (three loaders, mostly start-up)"] = round(time.perf_counter() - start, 2)
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(resume_with_workers())
