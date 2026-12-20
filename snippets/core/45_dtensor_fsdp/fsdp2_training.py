"""FSDP2: fully_shard training equals one process

From torch-tour core/45, DeviceMesh, DTensor and FSDP2. Runs on its own; needs torch.

Generated from src/torch_tour/core/t45_dtensor_fsdp.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import itertools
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
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import fully_shard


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


_TIMEOUT = 120.0


def _mlp(sizes: tuple[int, ...] = (4, 8, 4), seed: int = 0) -> nn.Sequential:
    """Linear layers with ReLU between them; weights depend only on `seed`.

    Every rank must start from the same weights for the comparison with one
    process to mean anything, and a private generator gives that without
    touching the global RNG.
    """
    layers: list[nn.Module] = []
    for i, (fan_in, fan_out) in enumerate(itertools.pairwise(sizes)):
        layers += [nn.Linear(fan_in, fan_out)] + ([nn.ReLU()] if i < len(sizes) - 2 else [])
    model = nn.Sequential(*layers)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.5)
    return model


def _data(*shape: int, seed: int) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def _shard_layers(model: nn.Sequential, mesh: DeviceMesh, **options: Any) -> nn.Sequential:
    """fully_shard bottom-up: each Linear is its own communication group, the
    root collects what is left. Root-only sharding would gather everything at
    once and leave nothing to overlap."""
    for layer in model:
        if isinstance(layer, nn.Linear):
            fully_shard(layer, mesh=mesh, **options)
    fully_shard(model, mesh=mesh, **options)
    return model


def _batch(step: int, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The global batch of one step; each rank uses its slice."""
    x = _data(size, 4, seed=100 + step)
    return x, torch.sin(x.sum(dim=1, keepdim=True)).expand(-1, 3) * 0.5


def fsdp_train_worker(
    rank: int, world_size: int, steps: int, batch_size: int, lr: float, tensorboard: bool
) -> dict[str, Any]:
    """FSDP2 training on this rank's slice of every global batch."""
    mesh = init_device_mesh("cpu", (world_size,))
    model = _shard_layers(_mlp((4, 16, 16, 3)), mesh)
    shards = [
        {
            "parameter": name,
            "global shape": tuple(p.shape),
            f"rank {rank} shape": tuple(p.to_local().shape),
            f"rank {rank} elements": p.to_local().numel(),
            "placements": str(p.placements),
        }
        for name, p in model.named_parameters()
    ]
    # The optimizer sees the sharded DTensor parameters: its state (here none
    # for SGD, two buffers for Adam) is sharded the same way for free.
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    writer = None
    if tensorboard and rank == 0:
        from torch_tour import tb

        writer = tb.make_writer("core/45", run=f"fsdp2-{world_size}proc")
    losses = []
    for step in range(steps):
        x, y = _batch(step, batch_size * world_size)
        mine = slice(rank * batch_size, (rank + 1) * batch_size)
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(model(x[mine]), y[mine])
        # Backward reduce-scatters: each rank receives the averaged gradient of
        # its own shard only, which is exactly what its optimizer step needs.
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        report({"kind": "step", "rank": rank, "step": step + 1, "loss": losses[-1]})
        if writer is not None:
            writer.add_scalar("train/loss_rank0", losses[-1], step + 1)
    if writer is not None:
        writer.close()
    return {
        "shards": shards,
        "losses": losses,
        # full_tensor() all-gathers; fine for a check, wasteful in real training.
        "parameters": torch.cat([p.detach().full_tensor().flatten() for p in model.parameters()]),
    }


def fsdp2_training(
    world_size: int = 2,
    steps: int = 30,
    batch_size: int = 8,
    lr: float = 0.1,
    tensorboard: bool = False,
):
    """Train a small MLP with `fully_shard` and yield one record per rank and
    step, then a summary with the shard layout and the comparison against the
    same training in one process on the full global batches."""
    args = (steps, batch_size, lr, tensorboard)
    finals: dict[int, dict[str, Any]] = {}
    for event in stream(fsdp_train_worker, world_size, args, timeout=_TIMEOUT):
        if event.final:
            finals[event.rank] = event.value
        else:
            yield event.value
    reference = _mlp((4, 16, 16, 3))
    optimizer = torch.optim.SGD(reference.parameters(), lr=lr)
    reference_losses = []
    for step in range(steps):
        x, y = _batch(step, batch_size * world_size)
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(reference(x), y)
        loss.backward()
        optimizer.step()
        reference_losses.append(loss.item())
    flat = torch.cat([p.detach().flatten() for p in reference.parameters()])
    shards = finals[0]["shards"]
    for rank in range(1, world_size):
        for row, other in zip(shards, finals[rank]["shards"], strict=True):
            row[f"rank {rank} shape"] = other[f"rank {rank} shape"]
            row[f"rank {rank} elements"] = other[f"rank {rank} elements"]
    yield {
        "kind": "summary",
        "shards": shards,
        # Uneven dim-0 sizes are split like torch.chunk: the last rank may hold less.
        "parameter elements per rank": [
            sum(row.pop(f"rank {r} elements") for row in shards) for r in range(world_size)
        ],
        "max parameter difference to single process": float(
            (finals[0]["parameters"] - flat).abs().max()
        ),
        "reference losses": reference_losses,
    }


if __name__ == "__main__":
    from pprint import pprint

    # The demo is a generator: it yields as it goes. Print the last result.
    *_, result = fsdp2_training()
    pprint(result)
