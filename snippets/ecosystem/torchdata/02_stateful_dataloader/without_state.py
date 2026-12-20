"""Resuming without state: what it costs

From torch-tour torchdata/02, StatefulDataLoader. Runs on its own; needs torch, torchdata.

Generated from src/torch_tour/ecosystem/torchdata/t02_stateful_dataloader.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Iterator
from typing import Any

import torch
import torchdata.stateful_dataloader as sdl
from torch.utils.data import DataLoader, Dataset, IterableDataset, Sampler, get_worker_info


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


class PlainSquares(Dataset):
    """The same data without state hooks; counts reads in a public attribute only."""

    def __init__(self, n: int = 20) -> None:
        self.n, self.reads = n, 0

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int) -> int:
        self.reads += 1
        return index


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


class PlainStream(IterableDataset):
    """The same stream without state; counts how many values it produced."""

    def __init__(self, n: int = 20) -> None:
        self.n, self.produced = n, 0

    def __iter__(self) -> Iterator[int]:
        for value in range(self.n):
            self.produced += 1
            yield value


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


def _resume_plain_stream(n: int, batch_size: int, stop_after: int) -> tuple:
    with warnings.catch_warnings():
        # See _loader: a library-internal deprecation warning.
        warnings.filterwarnings("ignore", message=".*set_vital.*", category=UserWarning)
        loader = sdl.StatefulDataLoader(PlainStream(n), batch_size=batch_size)
        it = iter(loader)
        before = [next(it).tolist() for _ in range(stop_after)]
        state = loader.state_dict()
        fresh = PlainStream(n)
        resumed = sdl.StatefulDataLoader(fresh, batch_size=batch_size)
    resumed.load_state_dict(state)
    after = [b.tolist() for b in resumed]
    return fresh, before, after


def without_state(n: int = 20, batch_size: int = 4, stop_after: int = 3) -> dict[str, Any]:
    """Without state hooks the loader can only replay and skip; a plain DataLoader cannot even do that.

    StatefulDataLoader resumes an iterable dataset without state_dict by
    restarting its iterator and discarding the items already returned, so
    every skipped item is read again. With a plain DataLoader the training
    script has to skip batches by hand, which also reads them again, and
    for a shuffled loader gets a different order unless the generator's
    state was saved too.
    """
    skipped = stop_after * batch_size
    # A stateful stream resumes at its saved position.
    stateful = _interrupt_and_resume("iterable", n, batch_size, stop_after, 0, 0)
    # A plain stream: StatefulDataLoader falls back to fast-forwarding.
    messages: list[str] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            messages.append(record.getMessage())

    # The fallback announces itself through this module's logger; collect the
    # message for display instead of letting it print, then detach again.
    log = logging.getLogger("torchdata.stateful_dataloader.stateful_dataloader")
    handler = _Collect()
    log.addHandler(handler)
    try:
        fresh, before, after = _resume_plain_stream(n, batch_size, stop_after)
    finally:
        log.removeHandler(handler)
    # A plain DataLoader: skip the first batches by hand.
    plain_data = PlainSquares(n)
    manual = DataLoader(plain_data, batch_size=batch_size)
    rest = [b.tolist() for i, b in enumerate(manual) if i >= stop_after]
    return {
        "items already consumed before the checkpoint": skipped,
        "ResumableStream: resumed correctly": stateful["before + after == uninterrupted"],
        "ResumableStream: items produced by the resumed run": sum(
            len(batch) for batch in stateful["after resuming"]
        ),
        "PlainStream: resumed correctly": before + after
        == [list(range(i, min(i + batch_size, n))) for i in range(0, n, batch_size)],
        "PlainStream: items produced by the resumed run": fresh.produced,
        "PlainStream: of which re-read only to be skipped": fresh.produced - (n - skipped),
        "plain DataLoader, skipping by hand: reads": plain_data.reads,
        "plain DataLoader: remaining batches": rest,
        "what StatefulDataLoader logged": messages,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(without_state())
