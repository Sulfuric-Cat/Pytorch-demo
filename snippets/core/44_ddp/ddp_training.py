"""Training with DDP equals single-process training

From torch-tour core/44, DistributedDataParallel. Runs on its own; needs torch.

Generated from src/torch_tour/core/t44_ddp.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import itertools
import math
import multiprocessing
import multiprocessing.connection
import os
import pickle
import tempfile
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler


class Unavailable(RuntimeError):
    """A feature cannot run on this machine. `reason` says why, `fix` how to enable it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(reason if not fix else f"{reason} {fix}")
        self.reason = reason
        self.fix = fix


# Generous on purpose: this bounds a hang, it is not the expected duration.
# Importing torch in each worker alone can take seconds on a busy machine.
DEFAULT_TIMEOUT = 120.0


# After the first failure the other ranks get this long to finish or fail on
# their own (their error messages are useful) before they are terminated.
_GRACE = 5.0


# Set inside a worker process; `report` writes to it.
_pipe: multiprocessing.connection.Connection | None = None


_rank = -1


@dataclass(frozen=True)
class Report:
    """One message from a worker: an intermediate record or its return value."""

    rank: int
    value: Any
    final: bool  # True for the worker function's return value


class WorkerError(RuntimeError):
    """One or more workers failed. `failures` maps rank to its traceback or reason."""

    def __init__(self, failures: dict[int, str]) -> None:
        self.failures = dict(sorted(failures.items()))
        parts = [f"--- rank {rank} ---\n{text.rstrip()}" for rank, text in self.failures.items()]
        super().__init__("distributed workers failed:\n" + "\n".join(parts))


def report(value: Any) -> None:
    """Send an intermediate record (for example one training step) to the parent.

    Outside a worker this does nothing, so the same function can also be run
    in-process as a single-process baseline.
    """
    if _pipe is not None:
        _pipe.send_bytes(pickle.dumps(("record", _rank, value)))


def stream(
    fn: Callable[..., Any],
    world_size: int = 2,
    args: tuple = (),
    *,
    backend: str | None = "gloo",
    timeout: float = DEFAULT_TIMEOUT,
) -> Iterator[Report]:
    """Like `launch`, but yield every `Report` as it arrives, so a GUI can draw
    a loss curve while the workers train.

    `backend="gloo"` initializes the default process group in each worker before
    `fn` runs and destroys it afterwards. `backend=None` only starts and
    supervises the processes; use it when `fn` does its own initialization
    (demos about `init_process_group` itself, or RPC, which has its own).

    Raises `Unavailable` when this machine cannot form a group at all, and
    `WorkerError` (with each failed rank's traceback) when a worker raises,
    dies, or does not finish within `timeout` seconds.
    """
    if world_size < 1:
        raise ValueError("world_size must be at least 1")
    if backend is not None:
        _require_backend(backend)

    # A context object instead of set_start_method(): the latter is global and
    # would change how every other library in this process starts children.
    ctx = multiprocessing.get_context("spawn")
    procs: list[Any] = []
    readers: dict[Any, int] = {}
    finished: set[int] = set()
    failures: dict[int, str] = {}
    init_failed = False
    deadline = time.monotonic() + timeout

    with tempfile.TemporaryDirectory(prefix="torch_tour_dist_") as tmp:
        store = str(Path(tmp) / "rendezvous")
        try:
            for rank in range(world_size):
                reader, writer = ctx.Pipe(duplex=False)
                proc = ctx.Process(
                    target=_bootstrap,
                    args=(fn, rank, world_size, args, backend, store, timeout, writer),
                    name=f"torch-tour-rank{rank}",
                )
                proc.start()
                # The parent must drop its copy of the write end, otherwise the
                # pipe never reports end-of-file when the worker dies.
                writer.close()
                procs.append(proc)
                readers[reader] = rank

            while readers:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    for rank in readers.values():
                        failures.setdefault(
                            rank, f"did not finish within {timeout:.0f} s and was terminated"
                        )
                    break
                for reader in multiprocessing.connection.wait(list(readers), timeout=remaining):
                    rank = readers[reader]
                    try:
                        kind, _, payload = pickle.loads(reader.recv_bytes())
                    except (EOFError, OSError):
                        # End of file: the worker is gone. Without a result or an
                        # error message before that, it died without a traceback.
                        del readers[reader]
                        reader.close()
                        if rank not in finished and rank not in failures:
                            procs[rank].join(1.0)
                            code = procs[rank].exitcode
                            failures[rank] = f"exited with code {code} without reporting a result"
                        continue
                    if kind == "record":
                        yield Report(rank, payload, final=False)
                    elif kind == "result":
                        finished.add(rank)
                        yield Report(rank, payload, final=True)
                    else:
                        failures[rank] = payload
                        init_failed = init_failed or kind == "init_error"
                if failures:
                    # Peers of a dead rank usually block in a collective. Do not
                    # wait the whole timeout for them.
                    deadline = min(deadline, time.monotonic() + _GRACE)
        finally:
            # Runs on success, on errors and when the consumer abandons the
            # generator: no worker may outlive the call.
            _stop(procs, wait=2.0 if not failures else 0.0)
            for reader in readers:
                reader.close()

    if init_failed:
        reason = next(iter(failures.values())).strip().splitlines()[-1]
        raise Unavailable(
            f"A {backend} process group of {world_size} local processes could not be formed "
            f"on this machine: {reason[:300]}",
            "Check that local TCP connections between processes are allowed.",
        )
    if failures:
        raise WorkerError(failures)


def _require_backend(backend: str) -> None:
    import torch.distributed as dist

    if not dist.is_available():
        raise Unavailable("This build of torch was compiled without torch.distributed.")
    if not dist.is_backend_available(backend):
        raise Unavailable(
            f"The {backend!r} backend of torch.distributed is not available in this build."
        )


def _stop(procs: list[Any], wait: float) -> None:
    """Join the workers; terminate, then kill, whichever is still running."""
    end = time.monotonic() + wait
    for proc in procs:
        proc.join(max(0.0, end - time.monotonic()))
    for proc in procs:
        if proc.is_alive():
            proc.terminate()
    for proc in procs:
        proc.join(3.0)
        if proc.is_alive():  # ignored SIGTERM, for example stuck in native code
            proc.kill()
            proc.join(3.0)
        proc.close()


def _exit_with_parent() -> None:
    """Worker side: stop when the parent disappears.

    `finally` in the parent covers every normal path, but not the parent being
    killed outright. Without this thread the workers would then wait in a
    collective until the group timeout, as orphan processes.
    """
    parent = multiprocessing.parent_process()
    while parent is not None and parent.is_alive():
        time.sleep(1.0)
    os._exit(1)


def _bootstrap(
    fn: Callable[..., Any],
    rank: int,
    world_size: int,
    args: tuple,
    backend: str | None,
    store_path: str,
    timeout: float,
    pipe: multiprocessing.connection.Connection,
) -> None:
    """Entry point of every worker process."""
    global _pipe, _rank
    _pipe, _rank = pipe, rank
    threading.Thread(target=_exit_with_parent, daemon=True).start()
    # Each worker would otherwise start one intra-op thread per core, and N
    # workers would fight over the same cores (oversubscription).
    torch.set_num_threads(1)
    import torch.distributed as dist

    stage = "init_error"
    try:
        if backend is not None:
            # Explicit store + rank + world_size is the first of the two documented
            # ways to initialize; the group timeout makes a lost peer an error.
            dist.init_process_group(
                backend,
                store=dist.FileStore(store_path, world_size),
                rank=rank,
                world_size=world_size,
                timeout=timedelta(seconds=timeout),
            )
        stage = "error"
        result = fn(rank, world_size, *args)
        message = pickle.dumps(("result", rank, result))
    except BaseException:
        message = pickle.dumps((stage, rank, traceback.format_exc()))
    finally:
        # The docs ask every rank to destroy its groups explicitly; relying on
        # garbage collection at interpreter exit can hang with several groups.
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass
    pipe.send_bytes(message)
    pipe.close()


def _generator(seed: int) -> torch.Generator:
    # A private Generator keeps the global RNG untouched, so calling a data
    # helper never changes the random numbers of the demo that called it.
    return torch.Generator().manual_seed(seed)


def blobs(
    n: int = 300, classes: int = 3, dim: int = 2, spread: float = 0.6, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gaussian clusters with centers on a circle (in the first two dimensions)."""
    g = _generator(seed)
    per = n // classes
    angles = torch.arange(classes) * 2 * math.pi / classes
    centers = torch.zeros(classes, dim)
    centers[:, 0], centers[:, 1] = 2 * torch.cos(angles), 2 * torch.sin(angles)
    x = torch.cat(
        [centers[c] + spread * torch.randn(per, dim, generator=g) for c in range(classes)]
    )
    y = torch.arange(classes).repeat_interleave(per)
    return x, y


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
    x, y = blobs(n=_SAMPLES, classes=3, seed=seed)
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
            report(record)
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
    x, y = blobs(n=_SAMPLES, classes=3, seed=seed)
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
    for event in stream(ddp_train_worker, world_size, args, timeout=_TIMEOUT):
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


if __name__ == "__main__":
    from pprint import pprint

    # The demo is a generator: it yields as it goes. Print the last result.
    *_, result = ddp_training()
    pprint(result)
