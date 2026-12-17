"""core/44 · DistributedDataParallel.

DDP is data parallelism across processes: every rank holds a full copy of the
model, computes gradients on its own shard of the batch, and the gradients are
averaged with an all_reduce during backward. Done right, N processes compute
exactly what one process would with an N times larger batch. This topic shows
that equality, the sampler that makes the shards, the knobs that change what is
communicated, and how such a job is launched with torchrun.

Docs: https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html
      https://docs.pytorch.org/docs/2.15/ddp_comm_hooks.html
      https://docs.pytorch.org/docs/2.15/distributed.optim.html
      https://docs.pytorch.org/docs/2.15/distributed.algorithms.join.html
      https://docs.pytorch.org/docs/2.15/distributed.elastic.html
"""

from __future__ import annotations

import copy
import itertools
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.algorithms import Join, Joinable, JoinHook
from torch.distributed.algorithms.ddp_comm_hooks import debugging_hooks, default_hooks
from torch.distributed.algorithms.ddp_comm_hooks import powerSGD_hook as powersgd
from torch.distributed.algorithms.ddp_comm_hooks.post_localSGD_hook import (
    PostLocalSGDState,
    post_localSGD_hook,
)
from torch.distributed.algorithms.model_averaging import averagers
from torch.distributed.optim import PostLocalSGDOptimizer, ZeroRedundancyOptimizer
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler

from torch_tour import data, parallel
from torch_tour.env import Unavailable, pick_device
from torch_tour.registry import Api, Topic, demo

_HOOKS = "torch.distributed.algorithms.ddp_comm_hooks"

TOPIC = Topic(
    id="core/44",
    title="DistributedDataParallel",
    summary=(
        "Multi-process data parallelism on CPU processes: the sampler's shards, a training "
        "run that matches single-process training, gradient averaging made visible, "
        "communication hooks, uneven inputs with Join, the distributed optimizers, and "
        "launching with torchrun."
    ),
    apis=(
        Api("torch.nn.parallel.DistributedDataParallel"),
        Api("torch.nn.parallel.DistributedDataParallel.no_sync"),
        Api("torch.nn.parallel.DistributedDataParallel.register_comm_hook"),
        Api("torch.utils.data.distributed.DistributedSampler"),
        Api("torch.nn.SyncBatchNorm"),
        Api("torch.nn.SyncBatchNorm.convert_sync_batchnorm"),
        Api("torch.distributed.GradBucket"),
        Api("torch.distributed.GradBucket.buffer"),
        Api("torch.distributed.GradBucket.index"),
        Api("torch.distributed.GradBucket.is_last"),
        Api("torch.distributed.GradBucket.gradients"),
        Api(f"{_HOOKS}.default_hooks.allreduce_hook"),
        Api(f"{_HOOKS}.default_hooks.fp16_compress_hook"),
        Api(f"{_HOOKS}.default_hooks.bf16_compress_hook"),
        Api(f"{_HOOKS}.default_hooks.fp16_compress_wrapper"),
        Api(f"{_HOOKS}.default_hooks.bf16_compress_wrapper"),
        Api(f"{_HOOKS}.powerSGD_hook.PowerSGDState"),
        Api(f"{_HOOKS}.powerSGD_hook.powerSGD_hook"),
        Api(f"{_HOOKS}.powerSGD_hook.batched_powerSGD_hook"),
        Api(f"{_HOOKS}.debugging_hooks.noop_hook"),
        Api(f"{_HOOKS}.post_localSGD_hook.post_localSGD_hook"),
        Api("torch.distributed.algorithms.Join"),
        Api("torch.distributed.algorithms.Join.notify_join_context"),
        Api("torch.distributed.algorithms.Joinable"),
        Api("torch.distributed.algorithms.Joinable.join_hook"),
        Api("torch.distributed.algorithms.Joinable.join_device"),
        Api("torch.distributed.algorithms.Joinable.join_process_group"),
        Api("torch.distributed.algorithms.JoinHook"),
        Api("torch.distributed.algorithms.JoinHook.main_hook"),
        Api("torch.distributed.algorithms.JoinHook.post_hook"),
        Api("torch.distributed.optim.ZeroRedundancyOptimizer"),
        Api("torch.distributed.optim.ZeroRedundancyOptimizer.consolidate_state_dict"),
        Api("torch.distributed.optim.ZeroRedundancyOptimizer.state_dict"),
        Api("torch.distributed.optim.PostLocalSGDOptimizer"),
        Api("torch.distributed.new_subgroups"),
        Api("torch.distributed.is_torchelastic_launched"),
        Api("torch.distributed.run.parse_args"),
        Api("torch.distributed.run.config_from_args"),
        Api("torch.multiprocessing.spawn"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/notes/ddp.html",
        "https://docs.pytorch.org/docs/2.15/distributed.html#launch-utility",
        "https://docs.pytorch.org/docs/2.15/elastic/run.html",
        "https://docs.pytorch.org/tutorials/beginner/ddp_series_theory.html",
    ),
)

_TIMEOUT = 120.0
# 240 samples split evenly for 2, 3 and 4 ranks, so no rank needs padding.
_SAMPLES = 240


def _mlp(seed: int, sizes: tuple[int, ...] = (2, 16, 3)) -> nn.Sequential:
    """A small MLP whose weights depend only on `seed`.

    Drawing the weights from a private generator gives every process the same
    model without touching the global RNG of whoever calls this.
    """
    layers: list[nn.Module] = []
    for i, (fan_in, fan_out) in enumerate(itertools.pairwise(sizes)):
        layers += [nn.Linear(fan_in, fan_out)] + ([nn.Tanh()] if i < len(sizes) - 2 else [])
    model = nn.Sequential(*layers)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.4)
    return model


def _flat(module: nn.Module, grads: bool = False) -> torch.Tensor:
    """All parameters (or their gradients) as one vector, for comparisons."""
    values = [p.grad if grads else p.detach() for p in module.parameters()]
    return torch.cat([v.flatten() for v in values]).clone()


def _batch(
    rank: int, step: int, features: int = 2, size: int = 8
) -> tuple[torch.Tensor, torch.Tensor]:
    """A deterministic regression batch that differs per rank and step."""
    generator = torch.Generator().manual_seed(1000 * step + rank)
    x = torch.randn(size, features, generator=generator)
    return x, x.sum(dim=1, keepdim=True).sin()


# ---------------------------------------------------------------------------
# DistributedSampler
# ---------------------------------------------------------------------------


@demo("DistributedSampler: which rank sees which sample")
def sampler_shards(
    world_size: int = 2,
    dataset_size: int = 9,
    epochs: int = 2,
    shuffle: bool = True,
    drop_last: bool = False,
    call_set_epoch: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """The indices each rank draws in each epoch.

    The sampler needs no process group when `num_replicas` and `rank` are given,
    so all ranks can be simulated right here.
    """
    dataset = TensorDataset(torch.arange(dataset_size))
    per_epoch: list[list[list[int]]] = []
    for epoch in range(epochs):
        shards = []
        for rank in range(world_size):
            sampler = DistributedSampler(
                dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=shuffle,
                seed=seed,
                drop_last=drop_last,
            )
            if call_set_epoch:
                # The permutation is seeded with seed + epoch. Without this call
                # every epoch replays the order of epoch 0, on every rank.
                sampler.set_epoch(epoch)
            shards.append(list(sampler))
        per_epoch.append(shards)
    first = per_epoch[0]
    drawn = [index for shard in first for index in shard]
    return {
        "epochs": per_epoch,
        "dataset_size": dataset_size,
        "samples per rank": len(first[0]),
        # All ranks must run the same number of steps, so the sampler either
        # repeats a few samples (drop_last=False) or drops the tail (True).
        "repeated in epoch 0": sorted({i for i in drawn if drawn.count(i) > 1}),
        "never drawn in epoch 0": sorted(set(range(dataset_size)) - set(drawn)),
        "epoch 1 differs from epoch 0": epochs > 1 and per_epoch[1] != per_epoch[0],
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def ddp_train_worker(
    rank: int,
    world_size: int,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    tensorboard: bool,
) -> dict[str, Any]:
    """Train on this rank's shard; report every step to the parent."""
    x, y = data.blobs(n=_SAMPLES, classes=3, seed=seed)
    dataset = TensorDataset(x, y)
    # Without arguments the sampler reads rank and world size from the group.
    sampler = DistributedSampler(dataset, shuffle=True, seed=seed)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler)
    # Wrapping the model is all DDP asks for: forward is unchanged, backward
    # all_reduces the gradients before returning.
    model = DistributedDataParallel(_mlp(seed))
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    writer = None
    if tensorboard and rank == 0:
        # One writer, on rank 0: N processes writing one event file would
        # interleave. Imported here because TensorBoard is slow to import and
        # every worker process pays for this module's imports at start.
        from torch_tour import tb

        writer = tb.make_writer("core/44", run=f"ddp-{world_size}proc")
    losses: list[float] = []
    epoch = 0
    while len(losses) < steps:
        sampler.set_epoch(epoch)
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            record = {"kind": "step", "rank": rank, "step": len(losses), "loss": losses[-1]}
            parallel.report(record)
            if writer is not None:
                writer.add_scalar("train/loss_rank0", losses[-1], len(losses))
            if len(losses) == steps:
                break
        epoch += 1
    if writer is not None:
        writer.close()
    return {"losses": losses, "parameters": _flat(model.module)}


def _single_process_reference(
    world_size: int, steps: int, batch_size: int, lr: float, seed: int
) -> dict[str, Any]:
    """The same training in one process: each step uses the union of the
    batches the ranks would draw, as one batch of world_size * batch_size."""
    x, y = data.blobs(n=_SAMPLES, classes=3, seed=seed)
    dataset = TensorDataset(x, y)
    samplers = [
        DistributedSampler(dataset, num_replicas=world_size, rank=r, shuffle=True, seed=seed)
        for r in range(world_size)
    ]
    model = _mlp(seed)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    losses: list[float] = []
    epoch = 0
    while len(losses) < steps:
        for sampler in samplers:
            sampler.set_epoch(epoch)
        orders = [torch.tensor(list(sampler)) for sampler in samplers]
        for start in range(0, len(orders[0]), batch_size):
            index = torch.cat([order[start : start + batch_size] for order in orders])
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[index]), y[index])
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            if len(losses) == steps:
                break
        epoch += 1
    return {"losses": losses, "parameters": _flat(model)}


@demo("Training with DDP equals single-process training", slow=True, fast={"steps": 6})
def ddp_training(
    world_size: int = 2,
    steps: int = 40,
    batch_size: int = 8,
    lr: float = 0.2,
    seed: int = 0,
    tensorboard: bool = False,
):
    """Train a small classifier with DDP and yield one record per rank and step
    while the workers run, then a summary that compares the result with
    single-process training on the same global batches."""
    args = (steps, batch_size, lr, seed, tensorboard)
    finals: dict[int, dict[str, Any]] = {}
    # stream() hands over each record the moment a worker reports it, which is
    # what lets the notebook draw the curves while the processes still train.
    for event in parallel.stream(ddp_train_worker, world_size, args, timeout=_TIMEOUT):
        if event.final:
            finals[event.rank] = event.value
        else:
            yield event.value
    reference = _single_process_reference(world_size, steps, batch_size, lr, seed)
    parameters = [finals[rank]["parameters"] for rank in range(world_size)]
    # Each rank's loss is over its own shard. Their mean is the loss of the
    # global batch, because all shards have the same size.
    mean_loss = torch.tensor([finals[r]["losses"] for r in range(world_size)]).mean(dim=0)
    yield {
        "kind": "summary",
        "world_size": world_size,
        "global batch": world_size * batch_size,
        "max parameter difference between ranks": max(
            float((p - parameters[0]).abs().max()) for p in parameters
        ),
        "max parameter difference to single process": float(
            (parameters[0] - reference["parameters"]).abs().max()
        ),
        "max loss difference to single process": float(
            (mean_loss - torch.tensor(reference["losses"])).abs().max()
        ),
        "reference losses": reference["losses"],
    }


# ---------------------------------------------------------------------------
# Gradient averaging, one step
# ---------------------------------------------------------------------------


def gradient_averaging_worker(rank: int, world_size: int) -> dict[str, torch.Tensor]:
    """One backward pass with and without DDP on the same data."""
    x, y = _batch(rank, step=0, features=3)
    # Deliberately a different initialization on every rank.
    plain = _mlp(seed=rank, sizes=(3, 1))
    before = _flat(plain)
    # Constructing DDP broadcasts rank 0's parameters and buffers to everyone,
    # so ranks cannot start from different weights by accident.
    model = DistributedDataParallel(plain)
    after_wrap = _flat(model.module)

    # What this rank would compute alone, on a copy that DDP does not see.
    alone = copy.deepcopy(model.module)
    nn.functional.mse_loss(alone(x), y).backward()

    nn.functional.mse_loss(model(x), y).backward()
    return {
        "parameters before wrapping": before,
        "parameters after wrapping": after_wrap,
        "local gradient": _flat(alone, grads=True),
        "gradient after DDP backward": _flat(model.module, grads=True),
    }


@demo("One step: DDP's gradient is the mean of the local gradients", slow=True)
def gradient_averaging(world_size: int = 2) -> dict[str, Any]:
    """Per-rank gradients of a 4-parameter model before and after DDP's all_reduce."""
    per_rank = parallel.launch(gradient_averaging_worker, world_size, timeout=_TIMEOUT)
    local = torch.stack([result["local gradient"] for result in per_rank])
    synced = torch.stack([result["gradient after DDP backward"] for result in per_rank])
    return {
        # Lists with one tensor per rank, ready to be drawn as rows.
        "parameters before wrapping": [r["parameters before wrapping"] for r in per_rank],
        "parameters after wrapping": [r["parameters after wrapping"] for r in per_rank],
        "local gradient": list(local),
        "gradient after DDP backward": list(synced),
        "mean of local gradients": local.mean(dim=0),
        # The mean, not the sum: that is why the learning rate of a single-process
        # run with the same global batch carries over unchanged.
        "max |DDP gradient - mean|": float((synced - local.mean(dim=0)).abs().max()),
    }


# ---------------------------------------------------------------------------
# SyncBatchNorm
# ---------------------------------------------------------------------------


def sync_batchnorm_worker(rank: int, world_size: int) -> dict[str, Any]:
    """Convert BatchNorm to SyncBatchNorm and try to use it on this device."""
    model = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Linear(8, 1))
    # The conversion is a pure module rewrite and works on any device.
    converted = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    out: dict[str, Any] = {"BatchNorm1d became": type(converted[1]).__name__}
    device = pick_device()
    if device.type == "cuda":
        device = torch.device("cuda", rank % torch.cuda.device_count())
    out["device"] = str(device)
    x = torch.randn(16, 4, generator=torch.Generator().manual_seed(rank)).to(device)
    converted = converted.to(device)
    try:
        ddp = DistributedDataParallel(converted)
        ddp(x).sum().backward()
        # With synchronization the statistics cover all ranks' batches, so every
        # rank ends with the same running mean.
        out["DistributedDataParallel(model)"] = "works"
        out["running_mean[:3]"] = [round(v, 5) for v in ddp.module[1].running_mean[:3].tolist()]
    except (ValueError, RuntimeError) as err:
        out["DistributedDataParallel(model)"] = f"{type(err).__name__}: {err}"
        try:
            converted(x)
            out["forward without DDP"] = "works"
        except (ValueError, RuntimeError) as inner:
            out["forward without DDP"] = f"{type(inner).__name__}: {inner}"
    return out


@demo("SyncBatchNorm: converts anywhere, runs on accelerators only", slow=True)
def sync_batchnorm(world_size: int = 2) -> list[dict[str, Any]]:
    """`convert_sync_batchnorm` on this machine's device, and what happens next.

    Plain BatchNorm under DDP normalizes with each rank's own batch statistics.
    SyncBatchNorm all_reduces the statistics instead, but its implementation
    only accepts accelerator tensors: on CPU the report shows the error text.
    """
    # The outcome is returned as data rather than raised as Unavailable: what
    # the layer does on this machine is the lesson, and the conversion did run.
    per_rank = parallel.launch(sync_batchnorm_worker, world_size, timeout=_TIMEOUT)
    return [{"rank": rank, **facts} for rank, facts in enumerate(per_rank)]


# ---------------------------------------------------------------------------
# no_sync, unused parameters
# ---------------------------------------------------------------------------


def no_sync_worker(rank: int, world_size: int) -> dict[str, torch.Tensor]:
    """Accumulate two batches, communicating only for the second."""
    model = DistributedDataParallel(_mlp(seed=0, sizes=(3, 1)))
    first, second = _batch(rank, 0, features=3), _batch(rank, 1, features=3)
    with model.no_sync():
        # Inside the context backward skips the all_reduce: gradients stay local.
        nn.functional.mse_loss(model(first[0]), first[1]).backward()
    inside = _flat(model.module, grads=True)
    # The first synchronized backward reduces what has accumulated so far, both
    # batches, in a single round of communication.
    nn.functional.mse_loss(model(second[0]), second[1]).backward()
    return {"inside no_sync": inside, "after the next backward": _flat(model.module, grads=True)}


@demo("no_sync: accumulate gradients, communicate once", slow=True)
def no_sync_accumulation(world_size: int = 2) -> dict[str, Any]:
    """Gradients of two batches accumulated with one all_reduce instead of two."""
    per_rank = parallel.launch(no_sync_worker, world_size, timeout=_TIMEOUT)
    inside = [result["inside no_sync"] for result in per_rank]
    after = [result["after the next backward"] for result in per_rank]
    return {
        "inside no_sync": inside,
        "after the next backward": after,
        # Local gradients differ between ranks; reduced ones cannot.
        "ranks agree inside no_sync": all(torch.equal(g, inside[0]) for g in inside),
        "ranks agree after the next backward": all(torch.equal(g, after[0]) for g in after),
    }


class TwoBranches(nn.Module):
    """A model whose second branch is skipped, so its parameters get no gradient."""

    def __init__(self) -> None:
        super().__init__()
        self.used = nn.Linear(3, 1)
        self.skipped = nn.Linear(3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.used(x)


def unused_parameters_worker(rank: int, world_size: int) -> dict[str, str]:
    """Three iterations with a never-used layer, under three DDP settings."""
    settings = {
        "default": {},
        "find_unused_parameters=True": {"find_unused_parameters": True},
        "static_graph=True": {"static_graph": True},
    }
    x, y = _batch(rank, 0, features=3)
    out: dict[str, str] = {}
    for name, kwargs in settings.items():
        model = DistributedDataParallel(TwoBranches(), **kwargs)
        done = 0
        try:
            for _ in range(3):
                model.zero_grad()
                nn.functional.mse_loss(model(x), y).backward()
                done += 1
            out[name] = "3 iterations ran"
        except RuntimeError as err:
            # DDP waits for every parameter's gradient before it finishes the
            # reduction, and notices at the start of the next forward.
            out[name] = f"failed in iteration {done + 1}: {str(err)[:118]}..."
    return out


@demo("Unused parameters: find_unused_parameters and static_graph", slow=True)
def unused_parameters(world_size: int = 2) -> list[dict[str, str]]:
    """What DDP does when a parameter takes no part in the loss.

    `find_unused_parameters=True` walks the autograd graph after every forward
    to mark such parameters as ready (extra cost per step). `static_graph=True`
    promises that the set of used parameters never changes, so DDP records it
    once in the first iteration.
    """
    # All three settings run in one launch: the failing one raises on every rank
    # at the same point, before anything is sent, so the group stays usable.
    per_rank = parallel.launch(unused_parameters_worker, world_size, timeout=_TIMEOUT)
    return [
        {"setting": name, **{f"rank {r}": result[name] for r, result in enumerate(per_rank)}}
        for name in per_rank[0]
    ]


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------


def checkpoint_worker(rank: int, world_size: int, path: str) -> dict[str, Any]:
    """Rank 0 saves; every rank loads onto its own device."""
    model = DistributedDataParallel(_mlp(seed=0))
    x, y = _batch(rank, 0)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    nn.functional.mse_loss(model(x), y.expand(-1, 3)).backward()
    optimizer.step()
    if rank == 0:
        # All ranks hold identical weights, so one file is enough, and several
        # processes writing the same path would corrupt it. Saving model.module
        # keeps the "module." prefix of the wrapper out of the keys.
        torch.save(model.module.state_dict(), path)
    # Nobody may read before rank 0 has finished writing.
    dist.barrier()
    # A checkpoint remembers the device it was saved from. Without map_location
    # every rank would load rank 0's tensors onto rank 0's device.
    device = pick_device()
    state = torch.load(path, map_location=device, weights_only=True)
    restored = _mlp(seed=123)
    restored.load_state_dict(state)
    return {
        "wrote the file": rank == 0,
        "keys of ddp.state_dict()": list(model.state_dict())[:2],
        "keys of ddp.module.state_dict()": list(model.module.state_dict())[:2],
        "loaded onto": str(next(iter(state.values())).device),
        "restored == own weights": bool(torch.equal(_flat(restored), _flat(model.module))),
    }


@demo("Checkpoint from rank 0 only, load with map_location", slow=True)
def rank0_checkpoint(world_size: int = 2) -> list[dict[str, Any]]:
    """Save once, from rank 0, and load on every rank."""
    with tempfile.TemporaryDirectory() as tmp:
        # One path for all ranks: on a real cluster it must be on storage that
        # every node can read, or only rank 0's node would find the file.
        per_rank = parallel.launch(
            checkpoint_worker, world_size, (str(Path(tmp) / "model.pt"),), timeout=_TIMEOUT
        )
    return [{"rank": rank, **facts} for rank, facts in enumerate(per_rank)]


# ---------------------------------------------------------------------------
# Communication hooks
# ---------------------------------------------------------------------------


def comm_hooks_worker(rank: int, world_size: int, approximation_rank: int) -> dict[str, Any]:
    """The gradient each hook delivers, for the same model and data."""
    base = _mlp(seed=0, sizes=(4, 32, 32, 1))
    x, y = _batch(rank, 0, features=4, size=16)
    alone = copy.deepcopy(base)
    nn.functional.mse_loss(alone(x), y).backward()
    out: dict[str, Any] = {"local": _flat(alone, grads=True)}
    seen: list[dict[str, Any]] = []

    def counting_hook(state, bucket):
        # A hook receives each gradient bucket (a flat tensor holding several
        # parameters' gradients) and returns a Future of the reduced tensor.
        # No type hints here on purpose: DDP compares the hook's annotations with
        # the GradBucket class itself, and this module's postponed annotations
        # (`from __future__ import annotations`) are strings, which it rejects.
        seen.append(
            {
                "bucket": bucket.index(),
                "elements": bucket.buffer().numel(),
                "dtype": str(bucket.buffer().dtype),
                "tensors in bucket": len(bucket.gradients()),
                "last bucket": bucket.is_last(),
            }
        )
        return default_hooks.allreduce_hook(state, bucket)

    def power_state() -> powersgd.PowerSGDState:
        # PowerSGD sends two low-rank factors instead of the gradient matrix.
        # start_powerSGD_iter=2: plain all_reduce first (the docs advise a
        # warm-up of about 10% of training); min_compression_rate=1 so that
        # even this small model's matrices are compressed.
        return powersgd.PowerSGDState(
            process_group=None,
            matrix_approximation_rank=approximation_rank,
            start_powerSGD_iter=2,
            min_compression_rate=1,
        )

    hooks = default_hooks
    # name -> (hook, whether it needs a PowerSGDState)
    registrations: dict[str, tuple[Any, bool]] = {
        "no hook (built-in all_reduce)": (None, False),
        "allreduce_hook": (hooks.allreduce_hook, False),
        "custom hook wrapping allreduce_hook": (counting_hook, False),
        "fp16_compress_hook": (hooks.fp16_compress_hook, False),
        "bf16_compress_hook": (hooks.bf16_compress_hook, False),
        "powerSGD_hook": (powersgd.powerSGD_hook, True),
        "fp16_compress_wrapper(powerSGD_hook)": (
            hooks.fp16_compress_wrapper(powersgd.powerSGD_hook),
            True,
        ),
        "bf16_compress_wrapper(powerSGD_hook)": (
            hooks.bf16_compress_wrapper(powersgd.powerSGD_hook),
            True,
        ),
        "batched_powerSGD_hook": (powersgd.batched_powerSGD_hook, True),
        "noop_hook": (debugging_hooks.noop_hook, False),
    }
    for name, (hook, needs_state) in registrations.items():
        try:
            # A hook can be registered only once per DDP instance, hence a fresh one.
            model = DistributedDataParallel(copy.deepcopy(base))
            state = power_state() if needs_state else None
            if hook is not None:
                model.register_comm_hook(state, hook)
            for _ in range(3):
                # Three backward passes: PowerSGD compresses from the third on.
                model.zero_grad()
                nn.functional.mse_loss(model(x), y).backward()
            result: dict[str, Any] = {"gradient": _flat(model.module, grads=True)}
            if state is not None:
                # (rate, elements before compression, elements after)
                result["compression"] = state.compression_stats()
            out[name] = result
        except (TypeError, RuntimeError, AssertionError) as err:
            message = str(err).strip() or "raised without a message inside the hook"
            out[name] = f"{type(err).__name__}: {message[:150]}"
    out["buckets"] = seen[:1]
    return out


@demo("Communication hooks: what is sent and how exact the result is", slow=True)
def comm_hooks(world_size: int = 2, approximation_rank: int = 1) -> dict[str, Any]:
    """Register each built-in hook and compare the gradient it produces with the
    exact mean of the local gradients, next to the payload it sends."""
    per_rank = parallel.launch(
        comm_hooks_worker, world_size, (approximation_rank,), timeout=_TIMEOUT
    )
    exact = torch.stack([result["local"] for result in per_rank]).mean(dim=0)
    elements = exact.numel()
    rows = []
    for name, result in per_rank[0].items():
        if name in ("local", "buckets"):
            continue
        if isinstance(result, str):
            rows.append({"hook": name, "outcome": result})
            continue
        gradients = [r[name]["gradient"] for r in per_rank]
        # Payload per backward pass, computed from the bucket size and what the
        # hook transmits; it is not measured on the wire.
        if name == "noop_hook":
            sent = 0.0
        elif "compression" in result and result["compression"][2]:
            sent = elements * 4 / result["compression"][0]
        else:
            sent = elements * 4.0
        if "fp16" in name:
            sent /= 2
        rows.append(
            {
                "hook": name,
                "outcome": "ran",
                "payload bytes per backward": round(sent),
                "relative error vs exact mean": float((gradients[0] - exact).norm() / exact.norm()),
                "ranks agree": all(torch.equal(g, gradients[0]) for g in gradients),
            }
        )
    return {
        "gradient elements": elements,
        "first bucket seen by the custom hook": per_rank[0]["buckets"],
        "hooks": rows,
    }


# ---------------------------------------------------------------------------
# Join: uneven inputs
# ---------------------------------------------------------------------------


class BatchCounterHook(JoinHook):
    """What a rank that ran out of data does for the counter below."""

    def __init__(self, counter: BatchCounter) -> None:
        self.counter = counter

    def main_hook(self) -> None:
        # Called repeatedly while other ranks still train: take part in their
        # all_reduce with a zero, so their call has a partner on this rank.
        active = torch.zeros(1)
        dist.all_reduce(active, group=self.counter.join_process_group)
        self.counter.total += int(active.item())

    def post_hook(self, is_last_joiner: bool) -> None:
        # Called once after every rank has joined; a place for final syncing.
        self.counter.last_joiner = is_last_joiner


class BatchCounter(Joinable):
    """Counts, on every rank, how many batches all ranks processed together.

    A minimal Joinable: one all_reduce per call, and a hook that shadows it.
    """

    def __init__(self) -> None:
        super().__init__()
        self.total = 0
        self.last_joiner = False

    def __call__(self) -> None:
        # Tells the enclosing Join that this rank is still active. Only the first
        # Joinable passed to Join performs the notification; here that is DDP.
        Join.notify_join_context(self)
        active = torch.ones(1)
        dist.all_reduce(active, group=self.join_process_group)
        self.total += int(active.item())

    def join_hook(self, **kwargs: Any) -> JoinHook:
        return BatchCounterHook(self)

    @property
    def join_device(self) -> torch.device:
        return torch.device("cpu")

    @property
    def join_process_group(self) -> Any:
        return dist.group.WORLD


def join_worker(rank: int, world_size: int, base_batches: int) -> dict[str, Any]:
    """Rank r has base_batches + 2 r batches: the ranks do not finish together."""
    batches = base_batches + 2 * rank
    model = DistributedDataParallel(_mlp(seed=0, sizes=(2, 8, 1)))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    counter = BatchCounter()
    out: dict[str, Any] = {"own batches": batches}

    def train(context: Join) -> int:
        done = 0
        with context:
            for step in range(batches):
                x, y = _batch(rank, step)
                optimizer.zero_grad()
                nn.functional.mse_loss(model(x), y).backward()
                optimizer.step()
                counter()
                done += 1
        return done

    # Without Join the rank with more batches would wait forever in backward for
    # gradients from a rank that has already left its loop.
    out["batches run inside Join"] = train(Join([model, counter]))
    out["batches counted over all ranks"] = counter.total
    out["was the last rank to join"] = counter.last_joiner
    out["parameters"] = _flat(model.module)
    try:
        # The alternative policy: stop every rank as soon as one runs out.
        train(Join([model, counter], throw_on_early_termination=True))
        out["throw_on_early_termination=True"] = "no error"
    except RuntimeError as err:
        out["throw_on_early_termination=True"] = f"RuntimeError: {err}"
    return out


@demo("Join: ranks with different numbers of batches", slow=True)
def join_uneven_inputs(world_size: int = 2, base_batches: int = 3) -> dict[str, Any]:
    """Train with uneven inputs under `Join`, with DDP and a custom `Joinable`."""
    per_rank = parallel.launch(join_worker, world_size, (base_batches,), timeout=_TIMEOUT)
    parameters = [result.pop("parameters") for result in per_rank]
    return {
        "ranks": [{"rank": rank, **facts} for rank, facts in enumerate(per_rank)],
        # A joined rank contributes zero gradients; the others divide by the
        # number of ranks that are still active, so the models stay in step.
        "parameters identical on all ranks": all(torch.equal(p, parameters[0]) for p in parameters),
        "sum of own batches": sum(result["own batches"] for result in per_rank),
    }


# ---------------------------------------------------------------------------
# Distributed optimizers
# ---------------------------------------------------------------------------


def zero_worker(rank: int, world_size: int, steps: int) -> dict[str, Any]:
    """Adam through ZeroRedundancyOptimizer next to plain Adam, same data."""
    sharded_model = DistributedDataParallel(_mlp(seed=0))
    plain_model = DistributedDataParallel(_mlp(seed=0))
    # Each rank keeps optimizer state (Adam's two moment buffers) only for its
    # share of the parameters, updates those, and broadcasts the new values.
    sharded = ZeroRedundancyOptimizer(
        sharded_model.parameters(), optimizer_class=torch.optim.Adam, lr=0.01
    )
    plain = torch.optim.Adam(plain_model.parameters(), lr=0.01)
    for step in range(steps):
        x, y = _batch(rank, step)
        for model, optimizer in ((sharded_model, sharded), (plain_model, plain)):
            optimizer.zero_grad()
            nn.functional.mse_loss(model(x), y.expand(-1, 3)).backward()
            optimizer.step()

    def state_elements(optimizer: torch.optim.Optimizer) -> int:
        buffers = [v for s in optimizer.state.values() for v in s.values() if v.ndim > 0]
        return sum(buffer.numel() for buffer in buffers)

    out: dict[str, Any] = {
        "parameters this rank updates": [
            tuple(p.shape) for group in sharded.optim.param_groups for p in group["params"]
        ],
        "Adam state elements with ZeRO": state_elements(sharded.optim),
        "Adam state elements without": state_elements(plain),
        "sharded": _flat(sharded_model.module),
        "plain": _flat(plain_model.module),
    }
    try:
        sharded.state_dict()
        out["state_dict() before consolidating"] = "worked"
    except RuntimeError as err:
        out["state_dict() before consolidating"] = f"RuntimeError: {str(err)[:62]}..."
    # For a checkpoint the shards must first be collected on one rank.
    sharded.consolidate_state_dict(to=0)
    if rank == 0:
        out["state entries after consolidate_state_dict(to=0)"] = len(sharded.state_dict()["state"])
    return out


@demo("ZeroRedundancyOptimizer: sharded optimizer state", slow=True, fast={"steps": 3})
def zero_redundancy_optimizer(world_size: int = 2, steps: int = 5) -> dict[str, Any]:
    """ZeRO stage 1: same parameters as a plain optimizer, a fraction of the
    optimizer state per rank."""
    per_rank = parallel.launch(zero_worker, world_size, (steps,), timeout=_TIMEOUT)
    sharded = [result.pop("sharded") for result in per_rank]
    plain = [result.pop("plain") for result in per_rank]
    return {
        "ranks": [{"rank": rank, **facts} for rank, facts in enumerate(per_rank)],
        "parameters identical on all ranks": all(torch.equal(p, sharded[0]) for p in sharded),
        # Updates are the same arithmetic, only spread over ranks.
        "max difference to plain Adam": float((sharded[0] - plain[0]).abs().max()),
    }


def post_local_sgd_worker(
    rank: int, world_size: int, steps: int, warmup_steps: int, period: int
) -> torch.Tensor:
    """Post-local SGD; returns this rank's parameters after every step."""
    model = DistributedDataParallel(_mlp(seed=0))
    # Subgroups of one rank each: after the warm-up, gradients are "averaged"
    # within a group of one, which means not communicated at all.
    subgroup, _ = dist.new_subgroups(group_size=1)
    state = PostLocalSGDState(
        process_group=None, subgroup=subgroup, start_localSGD_iter=warmup_steps
    )
    model.register_comm_hook(state, post_localSGD_hook)
    optimizer = PostLocalSGDOptimizer(
        optim=torch.optim.SGD(model.parameters(), lr=0.05),
        # warmup_steps must equal start_localSGD_iter: the hook stops global
        # gradient averaging exactly when the averager starts averaging weights.
        averager=averagers.PeriodicModelAverager(period=period, warmup_steps=warmup_steps),
    )
    snapshots = []
    for step in range(steps):
        x, y = _batch(rank, step)
        optimizer.zero_grad()
        nn.functional.mse_loss(model(x), y.expand(-1, 3)).backward()
        optimizer.step()
        snapshots.append(_flat(model.module))
    return torch.stack(snapshots)


@demo(
    "PostLocalSGDOptimizer: local steps with periodic averaging",
    slow=True,
    fast={"steps": 8, "period": 2},
)
def post_local_sgd(
    world_size: int = 2, steps: int = 16, warmup_steps: int = 4, period: int = 4
) -> dict[str, Any]:
    """How far the ranks' models drift apart between averaging steps."""
    if period < 2:
        raise ValueError("period must be at least 2; with 1 this is ordinary DDP")
    per_rank = parallel.launch(
        post_local_sgd_worker, world_size, (steps, warmup_steps, period), timeout=_TIMEOUT
    )
    stacked = torch.stack(per_rank)
    # Largest difference of any parameter between any rank and rank 0, per step.
    drift = (stacked - stacked[0]).abs().amax(dim=(0, 2))
    return {
        "step": list(range(1, steps + 1)),
        "max parameter difference between ranks": drift.tolist(),
        "steps where the ranks agree": [i + 1 for i, d in enumerate(drift.tolist()) if d == 0.0],
        "warmup_steps": warmup_steps,
        "period": period,
    }


# ---------------------------------------------------------------------------
# Launching
# ---------------------------------------------------------------------------

# What torchrun executes in every worker. It is an ordinary training script:
# no ranks or addresses on the command line, everything arrives in the environment.
TORCHRUN_SCRIPT = """\
import json, os, sys
from pathlib import Path

import torch
import torch.distributed as dist

names = ["RANK", "LOCAL_RANK", "GROUP_RANK", "ROLE_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE",
         "ROLE_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "OMP_NUM_THREADS"]
env = {name: os.environ.get(name) for name in names}
env.update({k: v for k, v in os.environ.items() if k.startswith("TORCHELASTIC_")})
attempt = int(os.environ["TORCHELASTIC_RESTART_COUNT"])
if sys.argv[2] == "fail-once" and attempt == 0 and env["RANK"] == "1":
    raise SystemExit(3)                      # simulate a crash in the first attempt

dist.init_process_group("gloo")              # env:// reads RANK, WORLD_SIZE, MASTER_*
x = torch.ones(1) * (dist.get_rank() + 1)
dist.all_reduce(x)
env["all_reduce(rank + 1)"] = x.item()
env["is_torchelastic_launched()"] = dist.is_torchelastic_launched()
out = Path(sys.argv[1]) / f"rank{dist.get_rank()}_attempt{attempt}.json"
out.write_text(json.dumps(env))
dist.destroy_process_group()
"""


@demo("torchrun: launch a script and read the environment it sets", slow=True)
def torchrun_launch(nproc: int = 2, fail_first_attempt: bool = False) -> dict[str, Any]:
    """Run a tiny script with `python -m torch.distributed.run` (what the
    `torchrun` command is) and collect the environment each worker saw.

    With `fail_first_attempt` rank 1 exits with an error once; `--max-restarts 1`
    lets the agent stop all workers and start the whole group again.
    """
    if sys.platform == "win32":
        # Both built-in rendezvous backends (c10d and static) create their
        # TCPStore with the default use_libuv=True and do not read USE_LIBUV,
        # while torch's Windows build has no libuv. So torchrun cannot start
        # workers on native Windows with this release.
        raise Unavailable(
            "torchrun cannot rendezvous on native Windows in torch 2.15: its stores ask "
            "for libuv, which the Windows build does not include.",
            "Use WSL, or start workers with torch.multiprocessing as the other demos do.",
        )
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "train.py"
        script.write_text(TORCHRUN_SCRIPT, encoding="utf-8")
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nproc-per-node={nproc}",
            # The c10d rendezvous on a port that is free right now. The default
            # (static rendezvous, port 29500) collides as soon as two jobs run
            # on one machine.
            "--rdzv-backend=c10d",
            f"--rdzv-endpoint=127.0.0.1:{parallel.free_port()}",
            "--max-restarts=1",
            # Keep the agent's log and error files inside the temporary folder.
            f"--log-dir={Path(tmp) / 'logs'}",
            str(script),
            tmp,
            "fail-once" if fail_first_attempt else "run",
        ]
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        try:
            output, _ = process.communicate(timeout=_TIMEOUT)
        except subprocess.TimeoutExpired:
            # SIGTERM first: the agent forwards it to its workers. Killing the
            # agent outright would leave them running.
            process.terminate()
            try:
                process.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
            raise RuntimeError(f"torchrun did not finish within {_TIMEOUT:.0f} s") from None
        files = sorted(Path(tmp).glob("rank*_attempt*.json"))
        workers = [json.loads(file.read_text()) for file in files]
    if process.returncode != 0:
        # The agent's traceback can be long; keep every line naming an error
        # (the inner cause comes first) plus the end of the output.
        errors = [line for line in output.splitlines() if "Error" in line]
        raise RuntimeError(
            f"torchrun exited with code {process.returncode}:\n"
            + "\n".join(errors[:20])
            + f"\n...\n{output[-1500:]}"
        )
    shown = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
    extra = ("TORCHELASTIC_RESTART_COUNT", "TORCHELASTIC_MAX_RESTARTS", "TORCHELASTIC_RUN_ID")
    return {
        "command": " ".join(["python", *command[1:-3], "train.py", "..."]),
        "workers": [
            {
                **{name: worker[name] for name in (*shown, *extra)},
                "all_reduce(rank + 1)": worker["all_reduce(rank + 1)"],
                "is_torchelastic_launched()": worker["is_torchelastic_launched()"],
            }
            for worker in workers
        ],
        "all TORCHELASTIC_* variables": sorted(
            k for k in workers[0] if k.startswith("TORCHELASTIC_")
        ),
        "OMP_NUM_THREADS set by torchrun": workers[0]["OMP_NUM_THREADS"],
        "attempts that completed": sorted({w["TORCHELASTIC_RESTART_COUNT"] for w in workers}),
        "agent reported a failed worker": "failed (exitcode: 3)" in output,
    }


@demo("torchrun's options, parsed without launching")
def torchrun_options(
    arguments: str = "--nnodes=1:4 --nproc-per-node=2 --max-restarts=3",
) -> dict[str, Any]:
    """How torchrun reads its command line: the launch configuration behind the flags."""
    from torch.distributed import run as torchrun

    saved = dict(os.environ)
    try:
        # With the variable already set, torchrun does not print its banner
        # about choosing a thread count for the workers.
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        args = torchrun.parse_args([*arguments.split(), "train.py", "--lr", "0.1"])
        # config_from_args sets OMP_NUM_THREADS=1 in this process when several
        # workers are requested; the finally block undoes that.
        config, entrypoint, script_args = torchrun.config_from_args(args)
    finally:
        os.environ.clear()
        os.environ.update(saved)
    return {
        "min_nodes : max_nodes": f"{config.min_nodes} : {config.max_nodes}",
        "nproc_per_node": config.nproc_per_node,
        # If any worker fails, all are stopped and the group is started again,
        # at most this many times. Scripts must therefore resume from a checkpoint.
        "max_restarts": config.max_restarts,
        "rdzv_backend": config.rdzv_backend,
        "rdzv_endpoint": config.rdzv_endpoint or "(default)",
        "monitor_interval (s)": config.monitor_interval,
        "start_method": config.start_method,
        "entrypoint": str(entrypoint),
        "arguments passed to the script": script_args,
    }


def spawn_worker(index: int, world_size: int, folder: str) -> None:
    """Target for torch.multiprocessing.spawn: the process index comes first."""
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=(Path(folder) / "rendezvous").as_uri(),
        rank=index,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    x = torch.ones(1) * (index + 1)
    dist.all_reduce(x)
    # spawn does not return values; a file (or a queue) carries them back.
    (Path(folder) / f"rank{index}.json").write_text(json.dumps({"rank": index, "sum": x.item()}))
    dist.destroy_process_group()


@demo("torch.multiprocessing.spawn: the other way to start the ranks", slow=True)
def spawn_utility(nprocs: int = 2) -> list[dict[str, Any]]:
    """Start the ranks from Python with `torch.multiprocessing.spawn` instead of torchrun."""
    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory() as tmp:
        # join=False returns a context right away, so the wait can have a deadline;
        # join=True would block for as long as a stuck worker lives.
        context = mp.spawn(
            spawn_worker, args=(nprocs, tmp), nprocs=nprocs, join=False, start_method="spawn"
        )
        deadline = time.monotonic() + _TIMEOUT
        try:
            # join() returns True once all processes have exited, and raises with
            # the worker's traceback if one of them failed.
            while not context.join(timeout=1.0):
                if time.monotonic() > deadline:
                    raise RuntimeError(f"workers did not finish within {_TIMEOUT:.0f} s")
        finally:
            for process in context.processes:
                if process.is_alive():
                    process.terminate()
                    process.join(5.0)
        files = sorted(Path(tmp).glob("rank*.json"))
        return [json.loads(file.read_text()) for file in files]
