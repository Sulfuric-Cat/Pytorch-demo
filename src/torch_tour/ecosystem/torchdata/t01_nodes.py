"""torchdata/01 · torchdata.nodes.

torch.utils.data's DataLoader is one large object with many switches.
torchdata.nodes takes it apart into small iterators ("nodes") that are
chained explicitly: a source, a map, a batcher, a prefetcher, a loader. Each
node can save and restore its position, so a pipeline can be checkpointed in
the middle of an epoch; parallel maps can use threads (cheap, and useful
whenever the work releases the GIL: I/O, decoding, most torch ops) or
processes; and several sources can be mixed with weights. The whole package is
labeled beta.

Docs: https://meta-pytorch.org/data/main/torchdata.nodes.html
      https://meta-pytorch.org/data/main/what_is_torchdata_nodes.html
      https://meta-pytorch.org/data/main/migrate_to_nodes_from_utils.html
"""

from __future__ import annotations

import functools
import os
import threading
import time
from collections import Counter
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler, default_collate

from torch_tour.env import Unavailable, optional_import, require
from torch_tour.registry import Api, Topic, demo

tn = optional_import("torchdata.nodes")

_N = "torchdata.nodes"
_BETA = "beta"

TOPIC = Topic(
    id="torchdata/01",
    title="torchdata.nodes",
    summary=(
        "Pipelines built from nodes: iterable, map-style and sampler sources, Mapper and "
        "ParallelMapper with threads or processes, Batcher and Unbatcher, Prefetcher and "
        "PinMemory, the Loader; writing a node; mixing sources with MultiNodeWeightedSampler "
        "and its StopCriteria; checkpointing mid-epoch with state_dict; and the migration "
        "from torch.utils.data with a throughput comparison."
    ),
    requires=("lib:torchdata",),
    apis=(
        Api(f"{_N}.BaseNode", stability=_BETA),
        Api(f"{_N}.BaseNode.reset", stability=_BETA),
        Api(f"{_N}.BaseNode.next", stability=_BETA),
        Api(f"{_N}.BaseNode.get_state", stability=_BETA),
        Api(f"{_N}.BaseNode.state_dict", stability=_BETA),
        Api(f"{_N}.Loader", stability=_BETA),
        Api(f"{_N}.Loader.state_dict", stability=_BETA),
        Api(f"{_N}.Loader.load_state_dict", stability=_BETA),
        Api(f"{_N}.IterableWrapper", stability=_BETA),
        Api(f"{_N}.MapStyleWrapper", stability=_BETA),
        Api(f"{_N}.SamplerWrapper", stability=_BETA),
        Api(f"{_N}.Mapper", stability=_BETA),
        Api(f"{_N}.ParallelMapper", stability=_BETA),
        Api(f"{_N}.Batcher", stability=_BETA),
        Api(f"{_N}.Unbatcher", stability=_BETA),
        Api(f"{_N}.Prefetcher", stability=_BETA),
        Api(f"{_N}.PinMemory", stability=_BETA),
        Api(f"{_N}.MultiNodeWeightedSampler", stability=_BETA),
        Api(f"{_N}.StopCriteria", stability=_BETA),
        Api(f"{_N}.Stateful", stability=_BETA),
        Api("torch.utils.data.DataLoader"),
        Api("torch.utils.data.RandomSampler"),
        Api("torch.utils.data.default_collate"),
    ),
    docs=(
        "https://meta-pytorch.org/data/main/what_is_torchdata_nodes.html",
        "https://meta-pytorch.org/data/main/migrate_to_nodes_from_utils.html",
        "https://meta-pytorch.org/data/main/torchdata.nodes.html",
    ),
)


# ---------------------------------------------------------------------------
# Data and map functions.
#
# ParallelMapper(method="process") sends map_fn to worker processes by
# pickling, so these are top-level functions and classes (spawn, the default
# on Windows and macOS, can only find objects by their importable name).
# ---------------------------------------------------------------------------


class SlowSquares(Dataset):
    """Item i is {"x": i, "x2": i * i}, after `delay` seconds, like a file read."""

    def __init__(self, n: int = 32, delay: float = 0.0) -> None:
        self.n, self.delay = n, delay

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if self.delay:
            time.sleep(self.delay)
        return {"x": torch.tensor(index), "x2": torch.tensor(index * index)}


def square(x: int) -> int:
    return x * x


def timed_work(item: int, delay: float, t0: float) -> dict[str, Any]:
    """Pretend to decode `item`, and record who did it and when.

    Every fourth item is four times slower, which makes out-of-order
    completion visible. time.time() is wall-clock time, comparable between
    processes (perf_counter is not).
    """
    start = time.time() - t0
    time.sleep(delay * (4 if item % 4 == 0 else 1))
    return {
        "item": item,
        "worker": f"pid {os.getpid()}"
        if threading.current_thread() is threading.main_thread()
        else threading.current_thread().name,
        "start": start,
        "end": time.time() - t0,
    }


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


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------


@demo("A first pipeline: source, map, batch, loader")
def first_pipeline(n: int = 10, batch_size: int = 3, drop_last: bool = False) -> dict[str, Any]:
    """Nodes are chained by passing one to the next; Loader turns the chain into an iterable.

    Each node is an iterator with reset(), next() and state_dict(). The
    Loader resets the root at the start of each epoch, which resets the
    whole chain. Note that Batcher drops a short last batch by default
    (drop_last=True), unlike DataLoader.
    """
    source = tn.IterableWrapper(range(n))
    mapped = tn.Mapper(source, square)
    batched = tn.Batcher(mapped, batch_size=batch_size, drop_last=drop_last)
    loader = tn.Loader(batched)
    first, second = list(loader), list(loader)
    flat = list(
        tn.Loader(
            tn.Unbatcher(tn.Batcher(tn.IterableWrapper(range(n)), batch_size, drop_last=False))
        )
    )
    return {
        "stages": [
            "IterableWrapper(range(n))",
            "Mapper(square)",
            f"Batcher({batch_size})",
            "Loader",
        ],
        "epoch 1": first,
        "epoch 2 (the Loader resets the chain)": second,
        # Mapper is a ParallelMapper with num_workers=0: one implementation.
        "type(Mapper(...))": type(mapped).__name__,
        "Unbatcher(Batcher(...)) gives back": flat,
    }


@demo("Map-style datasets and samplers as sources")
def map_style_sources(n: int = 6, seed: int = 0, epochs: int = 2) -> dict[str, Any]:
    """MapStyleWrapper reads dataset[i] for each index a sampler yields.

    SamplerWrapper turns a sampler into a node and calls set_epoch on it at
    every new epoch (when the sampler has it), as distributed samplers need.
    The random sampler gets its own generator, so the order is reproducible
    without touching the global seed.
    """
    dataset = [f"item{i}" for i in range(n)]
    sampler = RandomSampler(range(n), generator=torch.Generator().manual_seed(seed))
    # The Loader resets the chain each epoch; the sampler then draws a new order
    # from its generator, which carries on from where the last epoch left it.
    loader = tn.Loader(tn.MapStyleWrapper(dataset, sampler))
    orders = [list(loader) for _ in range(epochs)]
    indices = tn.Loader(
        tn.SamplerWrapper(RandomSampler(range(n), generator=torch.Generator().manual_seed(seed)))
    )
    return {
        "epochs (MapStyleWrapper)": orders,
        "every item once per epoch": all(sorted(o) == sorted(dataset) for o in orders),
        "MapStyleWrapper returns a": type(tn.MapStyleWrapper(dataset, sampler)).__name__,
        "SamplerWrapper yields indices": [list(indices) for _ in range(epochs)],
    }


@demo("Writing a node: a filter")
def custom_node(n: int = 20, divisor: int = 3) -> dict[str, Any]:
    """A node implements reset(initial_state), next() and get_state().

    The docs site (built from the main branch) lists a Filter node that the
    0.11 release does not have, which makes it a good first node to write.
    get_state must contain enough to resume: here, the source's own state.
    """

    class KeepIf(tn.BaseNode):
        SOURCE_KEY = "source"

        def __init__(self, source: Any, predicate: Any) -> None:
            super().__init__()
            self.source, self.predicate = source, predicate

        def reset(self, initial_state: dict | None = None) -> None:
            # Required: BaseNode.reset marks the node as initialised.
            super().reset(initial_state)
            self.source.reset(None if initial_state is None else initial_state[self.SOURCE_KEY])

        def next(self) -> Any:
            # StopIteration from the source ends this node too.
            while True:
                item = next(self.source)
                if self.predicate(item):
                    return item

        def get_state(self) -> dict:
            return {self.SOURCE_KEY: self.source.state_dict()}

    loader = tn.Loader(KeepIf(tn.IterableWrapper(range(n)), lambda x: x % divisor == 0))
    it = iter(loader)
    head = [next(it), next(it)]
    state = loader.state_dict()
    rest = list(it)
    resumed = tn.Loader(KeepIf(tn.IterableWrapper(range(n)), lambda x: x % divisor == 0))
    # load_state_dict applies to the next iteration of the new loader only.
    resumed.load_state_dict(state)
    after = list(resumed)
    return {
        "first two": head,
        "state_dict after two": state,
        "rest": rest,
        "a new loader resumed from the state": after,
        "resume gives exactly the rest": after == rest,
    }


@demo("ParallelMapper with threads: order and timing")
def parallel_threads(
    workers: int = 4, items: int = 16, delay: float = 0.02, in_order: bool = True
) -> dict[str, Any]:
    """Threads overlap work that waits (I/O, sleeps, most torch ops release the GIL).

    in_order=True returns items in source order, holding back fast items
    until the slow one before them is done; in_order=False returns each item
    as soon as it is ready. max_concurrent (default 2 * workers) bounds the
    items in flight, and so the memory used.
    """
    t0 = time.time()
    # functools.partial binds the extra arguments: map_fn receives one item.
    node = tn.ParallelMapper(
        tn.IterableWrapper(range(items)),
        functools.partial(timed_work, delay=delay, t0=t0),
        num_workers=workers,
        in_order=in_order,
        method="thread",
    )
    events = list(tn.Loader(node))
    wall = time.time() - t0
    serial = sum(delay * (4 if i % 4 == 0 else 1) for i in range(items))
    return {
        "order received": [e["item"] for e in events],
        "threads used": len({e["worker"] for e in events}),
        "wall seconds": round(wall, 3),
        "seconds if done one by one": round(serial, 3),
        "events": events,
    }


def _stop_process_workers(node: Any) -> None:
    """Shut down a process-mode ParallelMapper's workers now.

    torchdata 0.11 has no public shutdown: its iterator stops the workers only
    in a finalizer, which joins them with a short timeout but never terminates
    one that is still waiting. A pipeline kept alive (say, by a notebook cell)
    therefore keeps its worker processes, and they can outlive the notebook.
    This reaches the iterator through private attributes, so it is guarded.
    """
    inner = getattr(getattr(node, "_it", None), "_it", None)
    if inner is None or not hasattr(inner, "_shutdown"):
        return
    inner._shutdown()
    for worker in getattr(inner, "_workers", []):
        # Thread workers have no terminate(); process workers may still be alive.
        if hasattr(worker, "terminate") and worker.is_alive():
            worker.terminate()
            worker.join(timeout=5)


@demo("ParallelMapper with processes", slow=True, fast={"workers": 1, "items": 4})
def parallel_processes(workers: int = 2, items: int = 8, delay: float = 0.05) -> dict[str, Any]:
    """Processes sidestep the GIL for pure-Python work, at the price of start-up and pickling.

    Each worker is a new Python process ("spawn" here, the only choice on
    Windows): it imports torch and this module first, which takes seconds,
    and every item and result is pickled across. Use processes for
    CPU-bound Python code; threads for everything that releases the GIL.
    """
    t0 = time.time()
    node = tn.ParallelMapper(
        tn.IterableWrapper(range(items)),
        functools.partial(timed_work, delay=delay, t0=t0),
        num_workers=workers,
        method="process",
        # Explicit "spawn": the same behaviour on every OS (fork is Linux only).
        multiprocessing_context="spawn",
    )
    try:
        events = list(tn.Loader(node))
    finally:
        _stop_process_workers(node)
    return {
        "order received": [e["item"] for e in events],
        "processes used": len({e["worker"] for e in events}),
        "parent pid": os.getpid(),
        "wall seconds (start-up included)": round(time.time() - t0, 2),
        "first item started after (s)": round(min(e["start"] for e in events), 2),
        "events": events,
    }


@demo("Prefetcher and PinMemory")
def prefetch_and_pin(items: int = 6, prefetch_factor: int = 2) -> dict[str, Any]:
    """Prefetcher runs its source in a background thread and keeps a few items ready.

    PinMemory copies batches into page-locked memory in a background thread,
    so that a later .to(device, non_blocking=True) can overlap with compute.
    Pinning needs an accelerator; without one the PinMemory part is skipped.
    """
    # prefetch_factor bounds the queue: more items ready means more memory held.
    loader = tn.Loader(
        tn.Prefetcher(tn.IterableWrapper(range(items)), prefetch_factor=prefetch_factor)
    )
    out: dict[str, Any] = {"Prefetcher output": list(loader)}
    try:
        # On a CPU-only build PinMemory fails with an AssertionError from CUDA.
        require("accelerator")
    except Unavailable as err:
        out["PinMemory"] = f"skipped: {err.reason}"
        return out
    pinned = list(tn.Loader(tn.PinMemory(tn.IterableWrapper([torch.zeros(4)] * items))))
    out["PinMemory: is_pinned()"] = [t.is_pinned() for t in pinned]
    return out


@demo("Mixing sources with MultiNodeWeightedSampler")
def weighted_mixing(
    weight_a: float = 0.5,
    weight_b: float = 0.2,
    weight_c: float = 0.3,
    stop: str = "CYCLE_UNTIL_ALL_DATASETS_EXHAUSTED",
    seed: int = 0,
) -> dict[str, Any]:
    """Draw each item from a source chosen at random by weight; stop_criteria decides when to end.

    The sources have 100, 20 and 50 items. CYCLE_UNTIL_ALL_DATASETS_EXHAUSTED
    restarts a source that runs out until every source has been exhausted at
    least once; ALL_DATASETS_EXHAUSTED never restarts and keeps drawing from
    the sources that remain; FIRST_DATASET_EXHAUSTED stops at the first
    exhausted source; CYCLE_FOREVER never stops (only the first 300 items are
    taken here).
    """
    sizes = {"a": 100, "b": 20, "c": 50}
    offsets = {"a": 0, "b": 1000, "c": 2000}
    sources = {k: tn.IterableWrapper(range(offsets[k], offsets[k] + n)) for k, n in sizes.items()}
    weights = {"a": weight_a, "b": weight_b, "c": weight_c}
    sampler = tn.MultiNodeWeightedSampler(
        sources, weights, stop_criteria=getattr(tn.StopCriteria, stop), seed=seed
    )
    # CYCLE_FOREVER never raises StopIteration, so the loop must cap the count.
    items = []
    for item in tn.Loader(sampler):
        items.append(item)
        if len(items) >= 300:
            break

    def source_of(item: int) -> str:
        return "a" if item < 1000 else "b" if item < 2000 else "c"

    counts = Counter(source_of(i) for i in items)
    total_weight = sum(weights.values())
    return {
        "stop criteria": stop,
        "items drawn": len(items),
        "items per source": {k: counts.get(k, 0) for k in sizes},
        "source sizes": sizes,
        "observed share": {k: counts.get(k, 0) / max(len(items), 1) for k in sizes},
        "weight share": {k: w / total_weight for k, w in weights.items()},
        "first 20 sources": "".join(source_of(i) for i in items[:20]),
        "StopCriteria values": [c for c in dir(tn.StopCriteria) if c.isupper()],
    }


def _pipeline(n: int, batch_size: int, workers: int, seed: int) -> Any:
    """A pipeline with randomness, parallelism and batching: all must resume exactly."""
    sampler = RandomSampler(range(n), generator=torch.Generator().manual_seed(seed))
    node = tn.SamplerWrapper(sampler)
    node = tn.ParallelMapper(node, square, num_workers=workers, method="thread")
    node = tn.Batcher(node, batch_size=batch_size, drop_last=False)
    return tn.Loader(tn.Prefetcher(node, prefetch_factor=2))


@demo("Checkpointing mid-epoch with state_dict")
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


@demo("From torch.utils.data to nodes, side by side")
def migration(n: int = 12, batch_size: int = 4, seed: int = 0) -> dict[str, Any]:
    """The same shuffled, batched, collated stream from a DataLoader and from nodes.

    DataLoader(dataset, batch_size, shuffle=True, generator=g) is a
    RandomSampler, a fetch per index, batching, collation and (with
    workers) parallelism and prefetching. Spelled out as nodes, each step is
    a separate, replaceable, checkpointable piece. To compare orders, the
    DataLoader gets the sampler itself: with shuffle=True and generator=g it
    first draws a seed for its workers from g, so its RandomSampler would see
    g one draw later than the one built here.
    """
    dataset = SlowSquares(n)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=RandomSampler(dataset, generator=torch.Generator().manual_seed(seed)),
        # A separate generator for the workers' base seed keeps the global RNG untouched.
        generator=torch.Generator().manual_seed(seed + 1),
    )
    old = [b["x"].tolist() for b in loader]

    sampler = RandomSampler(dataset, generator=torch.Generator().manual_seed(seed))
    node = tn.SamplerWrapper(sampler)
    node = tn.ParallelMapper(node, dataset.__getitem__, num_workers=2, method="thread")
    node = tn.Batcher(node, batch_size=batch_size, drop_last=False)
    node = tn.Mapper(node, default_collate)
    node = tn.Prefetcher(node, prefetch_factor=2)
    new = [b["x"].tolist() for b in tn.Loader(node)]
    return {
        "DataLoader batches": old,
        "nodes batches": new,
        "identical": old == new,
        "nodes stages": [
            "SamplerWrapper(RandomSampler)",
            "ParallelMapper(dataset[i])",
            "Batcher",
            "Mapper(default_collate)",
            "Prefetcher",
            "Loader",
        ],
    }


@demo(
    "Throughput: DataLoader workers versus ParallelMapper threads",
    slow=True,
    fast={"items": 16, "max_workers": 2},
)
def throughput(items: int = 64, delay: float = 0.01, max_workers: int = 4) -> dict[str, Any]:
    """Items per second for a dataset whose reads wait `delay` seconds (like disk or network).

    Each loader runs two epochs. The first includes start-up: DataLoader
    workers are new processes (spawn here), threads start at once. The
    second shows the steady state, with persistent_workers=True keeping the
    DataLoader's processes alive between epochs. Threads suffice here
    because sleeping releases the GIL. Timings on a shared machine are
    noisy: compare trends, not single numbers.
    """
    dataset = SlowSquares(items, delay)
    rows = []
    for workers in sorted({0, max_workers // 2, max_workers}):
        loader = DataLoader(
            dataset,
            batch_size=8,
            num_workers=workers,
            multiprocessing_context="spawn" if workers else None,
            persistent_workers=workers > 0,
        )
        # num_workers=0 maps in the calling thread, like DataLoader's num_workers=0.
        node = tn.ParallelMapper(
            tn.IterableWrapper(range(items)),
            dataset.__getitem__,
            num_workers=workers,
            method="thread",
        )
        nodes = tn.Loader(tn.Mapper(tn.Batcher(node, 8, drop_last=False), default_collate))
        row: dict[str, Any] = {"workers": workers}
        for name, iterable in (("DataLoader", loader), ("nodes (threads)", nodes)):
            for epoch in (1, 2):
                start = time.perf_counter()
                for _ in iterable:
                    pass
                row[f"{name} epoch {epoch} items/s"] = round(
                    items / (time.perf_counter() - start), 1
                )
        rows.append(row)
        del loader  # shuts the persistent worker processes down
    return {"rows": rows, "items": items, "seconds per item": delay}
