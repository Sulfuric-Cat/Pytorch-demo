"""core/31 · Datasets and DataLoader.

A training loop wants batches; data arrives as files, rows or a stream of
records. torch.utils.data sits in between: a Dataset says how to get one
sample, a Sampler in which order, collate_fn how to stack samples into a
batch, and the DataLoader runs all of it, optionally in worker processes so
that loading overlaps with training. Most input-pipeline bugs (duplicated
samples, identical "random" augmentations, a slow GPU waiting on the CPU)
come from one of these pieces. The deprecated DataPipes are not shown; their
successor is torchdata.nodes.

Docs: https://docs.pytorch.org/docs/2.15/data.html
      https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html
      https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html
"""

from __future__ import annotations

import math
import multiprocessing
import os
import random
import time
import warnings
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import (
    BatchSampler,
    ChainDataset,
    ConcatDataset,
    DataLoader,
    Dataset,
    IterableDataset,
    RandomSampler,
    Sampler,
    SequentialSampler,
    StackDataset,
    Subset,
    SubsetRandomSampler,
    TensorDataset,
    WeightedRandomSampler,
    default_collate,
    default_convert,
    get_worker_info,
    random_split,
)
from torch.utils.data._utils.collate import collate, default_collate_fn_map
from torch.utils.data.distributed import DistributedSampler

from torch_tour.env import pick_device
from torch_tour.registry import Api, Topic, demo

_LOADER = "torch.utils.data.DataLoader"

TOPIC = Topic(
    id="core/31",
    title="Datasets and DataLoader",
    summary=(
        "Map-style and iterable datasets written from scratch, the ready-made dataset "
        "combinators, batching and collate functions (including padding variable-length "
        "sequences), every sampler with a weighted sampler fixing class imbalance, worker "
        "processes with the duplicated-IterableDataset bug and its fix, seeding, "
        "persistent workers, ordering and timeouts, pinned memory, and throughput "
        "against the number of workers."
    ),
    apis=(
        Api("torch.utils.data.Dataset"),
        Api("torch.utils.data.IterableDataset"),
        Api("torch.utils.data.TensorDataset"),
        Api("torch.utils.data.StackDataset"),
        Api("torch.utils.data.ConcatDataset"),
        Api("torch.utils.data.ChainDataset"),
        Api("torch.utils.data.Subset"),
        Api("torch.utils.data.random_split"),
        Api(_LOADER),
        Api("torch.utils.data.default_collate"),
        Api("torch.utils.data.default_convert"),
        Api("torch.utils.data._utils.collate.collate"),
        Api("torch.utils.data.get_worker_info"),
        Api("torch.utils.data.Sampler"),
        Api("torch.utils.data.SequentialSampler"),
        Api("torch.utils.data.RandomSampler"),
        Api("torch.utils.data.SubsetRandomSampler"),
        Api("torch.utils.data.WeightedRandomSampler"),
        Api("torch.utils.data.BatchSampler"),
        Api("torch.utils.data.distributed.DistributedSampler"),
        Api("torch.nn.utils.rnn.pad_sequence"),
        Api("torch.Tensor.pin_memory"),
        Api("torch.Tensor.is_pinned"),
        Api("torch.initial_seed"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/data.html",
        "https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html",
        "https://meta-pytorch.org/data/main/torchdata.nodes.html",
    ),
)

# ---------------------------------------------------------------------------
# Datasets, collate functions and worker hooks.
#
# Everything a DataLoader hands to worker processes (the dataset, collate_fn,
# worker_init_fn, the sampler) is defined at the top level of this module, not
# inside a demo function. On Windows and macOS, and whenever
# multiprocessing_context="spawn" or "forkserver" is used, each worker is a
# fresh Python process that receives these objects by pickling, and pickle can
# only refer to functions and classes it can import by name. A lambda or a
# class defined inside a function works with "fork" on Linux and fails
# everywhere else.
#
# On Linux with Python 3.13 the default is still "fork": fast, because the
# child starts as a copy of the parent, but Python 3.12+ warns
# (DeprecationWarning) when the parent already runs threads, as any process
# using torch does, and Python 3.14 makes "forkserver" the Linux default.
# The demos with workers take a `context` argument to try "spawn".
# ---------------------------------------------------------------------------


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


class Sequences(Dataset):
    """Integer token sequences of random length 1..max_len, with a label: their sum mod 2."""

    def __init__(self, n: int = 32, max_len: int = 10, seed: int = 0) -> None:
        g = torch.Generator().manual_seed(seed)
        lengths = torch.randint(1, max_len + 1, (n,), generator=g)
        self.items = [torch.randint(1, 10, (int(k),), generator=g) for k in lengths]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        tokens = self.items[index]
        return tokens, int(tokens.sum()) % 2


def pad_collate(batch: list[tuple[torch.Tensor, int]]) -> dict[str, torch.Tensor]:
    """Pad a batch of variable-length sequences to the longest one in the batch.

    default_collate stacks samples with torch.stack, which needs equal shapes.
    Padding per batch (not to a global maximum) wastes the least memory; the
    lengths and a mask tell the model which positions are real.
    """
    sequences, labels = zip(*batch, strict=True)
    lengths = torch.tensor([len(s) for s in sequences])
    # 0 is reserved as the padding token: real tokens are 1..9.
    padded = pad_sequence(list(sequences), batch_first=True, padding_value=0)
    mask = torch.arange(padded.shape[1])[None, :] < lengths[:, None]
    return {"tokens": padded, "lengths": lengths, "mask": mask, "labels": torch.tensor(labels)}


class WorkerProbe(Dataset):
    """Reports, for every index, which process loaded it and what its random generators gave."""

    def __init__(self, n: int = 8, delay: float = 0.0, slow_index: int = -1) -> None:
        self.n, self.delay, self.slow_index = n, delay, slow_index

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int) -> dict[str, Any]:
        # One deliberately slow item makes workers finish out of order.
        time.sleep(self.delay * (20 if index == self.slow_index else 1))
        info = get_worker_info()
        return {
            "index": index,
            "worker": -1 if info is None else info.id,
            "pid": os.getpid(),
            # The seed is a 64-bit unsigned number; collating it into an int64
            # tensor could overflow, so only its low 32 bits are reported.
            "seed mod 2**32": torch.initial_seed() % 2**32,
            "torch.rand": float(torch.rand(1)),
            # Deliberately NumPy's legacy global generator: it is the state
            # that worker processes inherit and that PyTorch reseeds.
            "numpy.random": float(np.random.rand()),  # noqa: NPY002
            "random.random": random.random(),
        }


class SlowSquares(Dataset):
    """Squares that take `delay` seconds each, like images decoded from disk."""

    def __init__(self, n: int = 64, delay: float = 0.005) -> None:
        self.n, self.delay = n, delay

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int) -> torch.Tensor:
        time.sleep(self.delay)
        return torch.full((16,), float(index * index))


def seed_worker(worker_id: int) -> None:
    """A worker_init_fn: seed libraries PyTorch does not seed for you.

    PyTorch seeds torch and Python's `random` in worker k with
    base_seed + k, and NumPy's global generator with a value derived from the
    same two numbers. Other libraries with their own global random state need
    the same treatment, and this is the place for it. As an example, `random`
    is reseeded here the way the docs' randomness notes show.
    """
    random.seed(torch.initial_seed() % 2**32)


@dataclass
class Point:
    """A custom sample type that default_collate does not know."""

    x: float
    y: float


def collate_points(batch: list[Point], *, collate_fn_map: dict | None = None) -> torch.Tensor:
    """How to batch Points: an (N, 2) tensor. The keyword argument is required by `collate`."""
    return torch.tensor([[p.x, p.y] for p in batch])


def _context(name: str) -> Any:
    """The multiprocessing context for DataLoader workers: None means the platform default."""
    return None if name == "default" else multiprocessing.get_context(name)


def _tolist(value: Any) -> Any:
    return value.tolist() if isinstance(value, torch.Tensor) else value


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------


@demo("A map-style Dataset from scratch")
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


@demo("An IterableDataset from scratch")
def iterable_style(end: int = 10, batch_size: int = 4) -> dict[str, Any]:
    """`__iter__` is the whole contract: for streams, generators and data without random access.

    There is no index, so there is no sampler and no shuffle; the dataset
    decides the order. The DataLoader still batches what the iterator yields.
    """
    dataset = CountStream(0, end)
    loader = DataLoader(dataset, batch_size=batch_size)
    out: dict[str, Any] = {
        "batches": [b["value"].tolist() for b in loader],
        # In the main process get_worker_info() is None.
        "worker ids seen with num_workers=0": sorted(
            {w for b in loader for w in b["worker"].tolist()}
        ),
    }
    try:
        len(loader)
    except TypeError as err:
        out["len(loader)"] = f"TypeError: {err}"
    try:
        DataLoader(dataset, shuffle=True)
    except ValueError as err:
        out["shuffle=True"] = f"ValueError: {str(err).splitlines()[0]}"
    return out


@demo("Ready-made datasets: Tensor, Stack, Concat, Chain, Subset, random_split")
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


@demo("Batching: batch_size, drop_last, shuffle, and batch_size=None")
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


@demo("A padding collate_fn for variable-length sequences")
def padding_collate(batch_size: int = 6, max_len: int = 10, seed: int = 0) -> dict[str, Any]:
    """default_collate cannot stack sequences of different lengths; a custom collate_fn pads them."""
    dataset = Sequences(32, max_len=max_len, seed=seed)
    try:
        # The default collate_fn stacks, and stacking needs equal lengths.
        next(iter(DataLoader(dataset, batch_size=batch_size)))
        default_result = "worked"
    except RuntimeError as err:
        default_result = "RuntimeError: " + str(err).splitlines()[0]
    batch = next(iter(DataLoader(dataset, batch_size=batch_size, collate_fn=pad_collate)))
    mask = batch["mask"]
    return {
        "default_collate": default_result,
        "padded tokens": batch["tokens"],
        "mask": mask,
        "lengths": batch["lengths"].tolist(),
        "labels": batch["labels"].tolist(),
        "padded shape": tuple(batch["tokens"].shape),
        "fraction of padding": float(1 - mask.float().mean()),
    }


@demo("Teaching collate a new type: collate_fn_map")
def collate_registry() -> dict[str, Any]:
    """`collate` walks the sample structure and looks each leaf type up in a map.

    `default_collate` is `collate` with `default_collate_fn_map`. Copying that
    map and adding an entry teaches it a new type without rewriting the
    recursion through tuples and dicts. Updating `default_collate_fn_map`
    itself also works, but changes every DataLoader in the process.
    """
    batch = [{"point": Point(0.0, 1.0), "label": 0}, {"point": Point(2.0, 3.0), "label": 1}]
    try:
        default_collate(batch)
        default_result = "worked"
    except TypeError as err:
        default_result = "TypeError: " + str(err).splitlines()[0][:90]
    # A copy plus one entry: the process-wide default map stays as it was.
    extended = {**default_collate_fn_map, Point: collate_points}
    result = collate(batch, collate_fn_map=extended)
    return {
        "default_collate": default_result,
        "types in default_collate_fn_map": [
            getattr(t, "__name__", str(t)) for t in default_collate_fn_map
        ],
        "with Point added: point": result["point"].tolist(),
        "with Point added: label": result["label"].tolist(),
        "default map left unchanged": Point not in default_collate_fn_map,
    }


class BucketBatchSampler(Sampler[list[int]]):
    """A custom batch sampler: batches of sequences of similar length.

    Shuffle all indices, cut them into pools of `pool` batches, sort each pool
    by length and cut it into batches, then shuffle the batches. Randomness
    survives, and padding shrinks because neighbours have similar lengths.
    """

    def __init__(
        self, lengths: Sequence[int], batch_size: int, pool: int = 4, seed: int = 0
    ) -> None:
        self.lengths, self.batch_size, self.pool = list(lengths), batch_size, pool
        self.generator = torch.Generator().manual_seed(seed)

    def __iter__(self) -> Iterator[list[int]]:
        order = torch.randperm(len(self.lengths), generator=self.generator).tolist()
        size = self.batch_size * self.pool
        batches = []
        for start in range(0, len(order), size):
            chunk = sorted(order[start : start + size], key=self.lengths.__getitem__)
            batches += [
                chunk[i : i + self.batch_size] for i in range(0, len(chunk), self.batch_size)
            ]
        for i in torch.randperm(len(batches), generator=self.generator).tolist():
            yield batches[i]

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)


@demo("Samplers: the order of indices")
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


@demo("A custom sampler that batches similar lengths")
def bucket_sampler(batch_size: int = 8, pool: int = 4, seed: int = 0) -> dict[str, Any]:
    """Compare the padding of random batches with that of length-bucketed batches."""
    dataset = Sequences(128, max_len=30, seed=seed)
    lengths = [len(dataset.items[i]) for i in range(len(dataset))]

    def padding(loader: DataLoader) -> tuple[float, list[list[int]]]:
        real = total = 0
        shown = []
        for batch in loader:
            real += int(batch["mask"].sum())
            total += batch["mask"].numel()
            shown.append(batch["lengths"].tolist())
        return 1 - real / total, shown

    # The baseline: plain shuffling, so neighbours have unrelated lengths.
    random_batches = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=pad_collate,
        generator=torch.Generator().manual_seed(seed),
    )
    # batch_sampler= hands the DataLoader whole batches of indices; it then
    # must not also get batch_size, shuffle, sampler or drop_last.
    bucketed = DataLoader(
        dataset,
        batch_sampler=BucketBatchSampler(lengths, batch_size, pool=pool, seed=seed),
        collate_fn=pad_collate,
    )
    random_padding, random_lengths = padding(random_batches)
    bucket_padding, bucket_lengths = padding(bucketed)
    return {
        "padding fraction, shuffled batches": random_padding,
        "padding fraction, bucketed batches": bucket_padding,
        "lengths in the first 4 shuffled batches": random_lengths[:4],
        "lengths in the first 4 bucketed batches": bucket_lengths[:4],
        "every index once per epoch": sorted(i for b in bucketed.batch_sampler for i in b)
        == list(range(len(dataset))),
    }


@demo("WeightedRandomSampler against class imbalance")
def weighted_sampler(
    counts: tuple[int, ...] = (900, 90, 10), draws: int = 1000, seed: int = 0
) -> dict[str, Any]:
    """Draw rare classes as often as common ones by giving each sample weight 1 / class count.

    The weights need not sum to one: they are relative. Sampling is with
    replacement, so the rare samples repeat many times per epoch; that is the
    price of balance (oversampling), and augmentation usually goes with it.
    """
    labels = torch.cat([torch.full((c,), k) for k, c in enumerate(counts)])
    class_count = torch.bincount(labels).float()
    # One weight per sample (not per class): every class then has the same
    # total weight, so each is drawn equally often on average.
    weights = 1.0 / class_count[labels]
    plain = RandomSampler(labels, num_samples=draws, generator=torch.Generator().manual_seed(seed))
    weighted = WeightedRandomSampler(
        weights, num_samples=draws, replacement=True, generator=torch.Generator().manual_seed(seed)
    )

    def drawn(sampler: Sampler) -> list[int]:
        return torch.bincount(labels[list(sampler)], minlength=len(counts)).tolist()

    weighted_indices = list(weighted)
    rare = [i for i in weighted_indices if labels[i] == len(counts) - 1]
    return {
        "classes": [f"class {k}" for k in range(len(counts))],
        "in the dataset": list(counts),
        "drawn by RandomSampler": drawn(plain),
        "drawn by WeightedRandomSampler": drawn(weighted),
        "weight of one sample per class": [float(1 / c) for c in counts],
        "rarest class: distinct samples drawn / draws": f"{len(set(rare))} / {len(rare)}",
    }


@demo("DistributedSampler: each process its own share")
def distributed_sampler(
    n: int = 10, num_replicas: int = 3, epoch: int = 0, shuffle: bool = True
) -> dict[str, Any]:
    """How the data is split between the processes of a data-parallel job.

    Each rank gets every num_replicas-th index of one shared (shuffled)
    order. The order depends on seed + epoch, so every rank must call
    `set_epoch` at the start of each epoch, or every epoch repeats one order. Passing
    `num_replicas` and `rank` explicitly lets this run without starting
    torch.distributed; core/44 uses it in a real DistributedDataParallel job.
    """
    data = Squares(n)
    shares = {}
    for rank in range(num_replicas):
        sampler = DistributedSampler(data, num_replicas=num_replicas, rank=rank, shuffle=shuffle)
        sampler.set_epoch(epoch)
        shares[f"rank {rank}"] = list(sampler)
    everything = [i for share in shares.values() for i in share]
    return {
        **shares,
        # Ranks must see the same number of batches, so the order is padded
        # by repeating its first indices (unless drop_last=True).
        "total indices handed out": len(everything),
        "repeated to even out": len(everything) - len(set(everything)),
        "per rank": math.ceil(n / num_replicas),
    }


@demo("IterableDataset with workers: duplicated data, and the fix")
def iterable_workers(
    end: int = 12, num_workers: int = 2, shard: bool = False, context: str = "default"
) -> dict[str, Any]:
    """Every worker gets a copy of an IterableDataset and runs its whole `__iter__`.

    Without sharding, two workers yield everything twice. The fix is inside
    the dataset: ask get_worker_info() which worker this is and how many
    there are, and yield only this worker's share.
    """
    # batch_size=None: one item at a time, so the arrival order is visible.
    loader = DataLoader(
        CountStream(0, end, shard=shard),
        batch_size=None,
        num_workers=num_workers,
        multiprocessing_context=_context(context),
    )
    items = [(int(item["value"]), int(item["worker"])) for item in loader]
    values = [value for value, _ in items]
    counts = Counter(values)
    return {
        "values in arrival order": values,
        "worker of each value": [worker for _, worker in items],
        "values delivered": len(values),
        "distinct values": len(counts),
        "values seen more than once": sorted(v for v, c in counts.items() if c > 1),
    }


@demo("Worker info and seeding")
def worker_seeding(num_workers: int = 2, seed: int = 0, context: str = "default") -> dict[str, Any]:
    """What each worker knows about itself, and how its random generators are seeded.

    The DataLoader draws one base seed per epoch from its `generator` (or the
    global generator) and gives worker k the seed base_seed + k for torch and
    Python's `random`, and a seed derived from both for NumPy. Different workers therefore produce
    different random augmentations, and a fixed generator makes the whole
    epoch reproducible.
    """

    def run(seed_value: int) -> list[dict[str, Any]]:
        # A fresh loader per run: the base seed is drawn from `generator`
        # each time an iterator (an epoch) starts.
        loader = DataLoader(
            WorkerProbe(8),
            batch_size=2,
            num_workers=num_workers,
            worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(seed_value),
            multiprocessing_context=_context(context),
        )
        rows = []
        for batch in loader:
            for i in range(len(batch["index"])):
                rows.append({key: _tolist(value[i]) for key, value in batch.items()})
        return rows

    first, again, other = run(seed), run(seed), run(seed + 1)
    columns = ("torch.rand", "numpy.random", "random.random")
    per_worker = {}
    for row in first:
        per_worker.setdefault(row["worker"], row)
    return {
        "rows": [{k: v for k, v in row.items() if k != "pid"} for row in first],
        "seeds of the workers (mod 2**32)": {w: r["seed mod 2**32"] for w, r in per_worker.items()},
        "workers' first draws differ": len({r["torch.rand"] for r in per_worker.values()})
        == len(per_worker),
        "same generator seed: same numbers": all(
            a[c] == b[c] for a, b in zip(first, again, strict=True) for c in columns
        ),
        "other generator seed: other numbers": any(
            a[c] != b[c] for a, b in zip(first, other, strict=True) for c in columns
        ),
        "start method used": context
        if context != "default"
        else multiprocessing.get_start_method(allow_none=True) or "platform default",
    }


@demo("Worker lifetime: persistent_workers, prefetch_factor, in_order")
def worker_lifecycle(num_workers: int = 2, delay: float = 0.01) -> dict[str, Any]:
    """The options that control when workers start, how far ahead they load, and in which order.

    - persistent_workers=True keeps the worker processes between epochs;
      otherwise every `iter(loader)` starts new ones (seconds with spawn).
    - prefetch_factor is how many batches each worker loads ahead (default 2
      when there are workers).
    - in_order=False hands out batches as they finish instead of in sampler
      order, so one slow sample does not hold up the rest.
    """
    out: dict[str, Any] = {}
    for persistent in (False, True):
        loader = DataLoader(
            WorkerProbe(4),
            batch_size=2,
            num_workers=num_workers,
            persistent_workers=persistent,
        )
        pids = [sorted({p for b in loader for p in b["pid"].tolist()}) for _epoch in range(2)]
        out[f"persistent_workers={persistent}: same processes in epoch 2"] = pids[0] == pids[1]
        del loader  # shuts the persistent workers down
    out["prefetch_factor default with workers"] = DataLoader(
        WorkerProbe(4), num_workers=num_workers
    ).prefetch_factor
    out["prefetch_factor with num_workers=0"] = DataLoader(WorkerProbe(4)).prefetch_factor

    for in_order in (True, False):
        loader = DataLoader(
            # Index 0 takes 20 times longer than the others.
            WorkerProbe(6, delay=delay, slow_index=0),
            batch_size=1,
            num_workers=num_workers,
            in_order=in_order,
        )
        out[f"in_order={in_order}: arrival order"] = [int(b["index"]) for b in loader]

    return out


@demo("timeout: give up on a stuck worker")
def worker_timeout(timeout: float = 0.2, sample_seconds: float = 0.6) -> dict[str, Any]:
    """With `timeout` > 0 the DataLoader raises if a batch takes longer than that.

    Without it (the default, 0) a worker stuck on a network read or a
    deadlock makes training hang silently. The error only stops waiting: the
    worker still finishes its sample before it can be shut down.
    """
    loader = DataLoader(
        WorkerProbe(2, delay=sample_seconds), batch_size=1, num_workers=1, timeout=timeout
    )
    batches = iter(loader)
    start = time.perf_counter()
    try:
        next(batches)
        message = "no error"
    except RuntimeError as err:
        message = str(err).splitlines()[0]
    raised_after = time.perf_counter() - start
    # Deleting the iterator shuts the worker down, which waits for its sample.
    del batches
    return {
        "error": message,
        "raised after (s, reported only)": raised_after,
        "worker shut down after (s, reported only)": time.perf_counter() - start,
    }


@demo("Pinned memory and non_blocking copies")
def pinned_memory(megabytes: int = 16) -> dict[str, Any]:
    """Page-locked host memory lets the accelerator copy asynchronously, by DMA.

    `pin_memory=True` makes the DataLoader copy each batch into pinned memory
    (in a background thread when there are workers), and `.to(device, non_blocking=True)` can then
    return before the copy is done, overlapping it with compute. Pinning only
    means something with an accelerator; on a CPU-only machine the
    DataLoader warns and skips it.
    """
    n = megabytes * 2**20 // 4
    # Four rows of float32 adding up to `megabytes`, fetched as one batch.
    dataset = TensorDataset(torch.zeros(4, n // 4))
    out: dict[str, Any] = {"accelerator": torch.accelerator.is_available()}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        batch = next(iter(DataLoader(dataset, batch_size=4, pin_memory=True)))[0]
    out["DataLoader warning"] = str(caught[0].message) if caught else "none"
    out["batch.is_pinned()"] = batch.is_pinned()
    if not torch.accelerator.is_available():
        out["note"] = (
            "No accelerator here: nothing can be pinned (Tensor.pin_memory() raises) and "
            "the copy timings below need a GPU, MPS or XPU device."
        )
        return out
    device = pick_device()
    pageable = torch.randn(n)
    pinned = pageable.pin_memory()

    def copy_seconds(source: torch.Tensor, non_blocking: bool) -> tuple[float, float]:
        # Two times: when .to() returned, and when the copy really finished.
        # With non_blocking from pinned memory the first is typically shorter.
        torch.accelerator.synchronize()
        start = time.perf_counter()
        target = source.to(device, non_blocking=non_blocking)
        returned = time.perf_counter() - start
        torch.accelerator.synchronize()
        del target
        return returned, time.perf_counter() - start

    for name, source in (("pageable", pageable), ("pinned", pinned)):
        for non_blocking in (False, True):
            returned, done = copy_seconds(source, non_blocking)
            key = f"{name}, non_blocking={non_blocking}"
            out[f"{key}: call returned after (s, reported only)"] = returned
            out[f"{key}: copy finished after (s, reported only)"] = done
    out["pinned.is_pinned()"] = pinned.is_pinned()
    return out


@demo(
    "Throughput against num_workers",
    slow=True,
    fast={"items": 32, "delay": 0.002, "max_workers": 1},
)
def throughput(
    items: int = 128, delay: float = 0.005, max_workers: int = 2, batch_size: int = 16
) -> dict[str, Any]:
    """Batches per second from a dataset that sleeps `delay` seconds per sample.

    The sleep stands in for reading and decoding a file, which waits rather
    than computes, so workers help even on a busy CPU. Starting the workers is
    part of the measured time: for a small dataset it can cancel the gain.
    The numbers are reported, not promised.
    """
    rows = []
    # Each setting gets a fresh DataLoader, so worker start-up is included.
    for workers in range(max_workers + 1):
        loader = DataLoader(SlowSquares(items, delay), batch_size=batch_size, num_workers=workers)
        start = time.perf_counter()
        batches = sum(1 for _ in loader)
        seconds = time.perf_counter() - start
        rows.append(
            {
                "num_workers": workers,
                "seconds": seconds,
                "batches per second": batches / seconds,
                "lower bound with perfect overlap (s)": items * delay / max(workers, 1),
            }
        )
    return {"rows": rows, "cpu count": os.cpu_count()}
