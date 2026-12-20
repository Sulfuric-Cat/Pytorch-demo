"""DTensor placements: Shard, Replicate, Partial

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
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import (
    DTensor,
    Partial,
    Placement,
    Replicate,
    Shard,
    distribute_tensor,
)
from torch.distributed.tensor.debug import CommDebugMode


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


def launch(
    fn: Callable[..., Any],
    world_size: int = 2,
    args: tuple = (),
    *,
    backend: str | None = "gloo",
    timeout: float = DEFAULT_TIMEOUT,
) -> list[Any]:
    """Run `fn(rank, world_size, *args)` on `world_size` processes; return the
    results ordered by rank. Records sent with `report` are dropped; use `stream`
    to see them."""
    events = stream(fn, world_size, args, backend=backend, timeout=timeout)
    results = {event.rank: event.value for event in events if event.final}
    return [results[rank] for rank in range(world_size)]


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


def _comms(mode: CommDebugMode) -> dict[str, int]:
    """Collective name -> how often it ran, from a CommDebugMode."""
    return {op.__name__: count for op, count in mode.get_comm_counts().items()}


def _attempt(fn: Callable[[], Any]) -> Any:
    """Run one part of a worker and keep its error text instead of failing the
    whole launch: which parts run on a CPU mesh is itself the lesson."""
    try:
        return fn()
    except (RuntimeError, AssertionError, ValueError, TypeError, NotImplementedError) as err:
        message = str(err).strip().splitlines()[0] if str(err).strip() else "(no message)"
        return f"{type(err).__name__}: {message[:160]}"


def _placements() -> dict[str, list[Placement]]:
    return {"Shard(0)": [Shard(0)], "Shard(1)": [Shard(1)], "Replicate()": [Replicate()]}


def placements_worker(rank: int, world_size: int, rows: int, cols: int) -> dict[str, Any]:
    """Distribute one matrix in several ways and record the local pieces."""
    mesh = init_device_mesh("cpu", (world_size,))
    full = torch.arange(float(rows * cols)).reshape(rows, cols)
    out: dict[str, Any] = {"local": {}, "redistribute": {}}
    tensors: dict[str, DTensor] = {}
    for name, placements in _placements().items():
        # distribute_tensor takes a full tensor on every rank and keeps only
        # this rank's piece. The data comes from rank 0 (src_data_rank=0), so
        # ranks that hold different values still end up consistent.
        tensors[name] = distribute_tensor(full, mesh, placements)
    # Partial: every rank holds a summand and the logical value is their sum.
    # Hermite's identity splits integers exactly: sum_r floor((x + r) / n) = x.
    summand = torch.div(full + rank, world_size, rounding_mode="floor")
    tensors["Partial()"] = DTensor.from_local(summand, mesh, [Partial()])
    for name, tensor in tensors.items():
        out["local"][name] = tensor.to_local().clone()
        # full_tensor() gathers (or reduces) the pieces into the logical value.
        out.setdefault("full_tensor() correct", {})[name] = torch.equal(tensor.full_tensor(), full)
    for source, target in itertools.product(tensors, ["Shard(0)", "Shard(1)", "Replicate()"]):
        if source == target:
            continue
        mode = CommDebugMode()
        with mode:
            moved = tensors[source].redistribute(mesh, _placements()[target])
        out["redistribute"][(source, target)] = {
            "collectives": _comms(mode) or "none (local slicing)",
            "same logical tensor": torch.equal(moved.full_tensor(), full),
        }
    out["Replicate() -> Partial()"] = _attempt(
        lambda: tensors["Replicate()"].redistribute(mesh, [Partial()])
    )
    # Different values on every rank: only rank 0's survive distribute_tensor.
    mine = torch.full((world_size, 2), float(rank))
    out["distribute_tensor of rank-specific data"] = distribute_tensor(
        mine, mesh, [Shard(0)]
    ).full_tensor()
    if world_size == 4:
        # Two mesh dimensions, one placement each: rows split over dim 0 of the
        # mesh, columns over dim 1, so each rank holds one block.
        grid = init_device_mesh("cpu", (2, 2))
        block = distribute_tensor(full, grid, [Shard(0), Shard(1)])
        out["local"]["(Shard(0), Shard(1)) on 2x2"] = block.to_local().clone()
    return out


def _owner_map(name: str, rows: int, cols: int, world_size: int) -> torch.Tensor:
    """Which rank holds each element: -1 for every rank, -2 for a partial sum."""
    owner = torch.full((rows, cols), -1, dtype=torch.long)
    if name == "Partial()":
        return owner.fill_(-2)
    if name.startswith("Shard"):
        dim = int(name[6])
        for rank in range(world_size):
            # The same arithmetic DTensor uses: torch.chunk sizes, so the last
            # ranks get fewer (or no) rows when the size does not divide evenly.
            size, offset = Shard.local_shard_size_and_offset((rows, cols)[dim], world_size, rank)
            index = [slice(None), slice(None)]
            index[dim] = slice(offset, offset + size)
            owner[tuple(index)] = rank
    if name.startswith("(Shard(0), Shard(1))"):
        for rank in range(4):
            r0, n0 = Shard.local_shard_size_and_offset(rows, 2, rank // 2)
            c0, m0 = Shard.local_shard_size_and_offset(cols, 2, rank % 2)
            owner[n0 : n0 + r0, m0 : m0 + c0] = rank
    return owner


def dtensor_placements(world_size: int = 2, rows: int = 6, cols: int = 4) -> dict[str, Any]:
    """One logical matrix, four ways to spread it over the ranks, and which
    collective `redistribute` needs to go from one way to another."""
    if world_size < 2:
        raise ValueError("world_size must be at least 2")
    per_rank = launch(placements_worker, world_size, (rows, cols), timeout=_TIMEOUT)
    # The owner maps are computed here from the placement rules rather than
    # sent back: they follow from the shapes alone, which is the point.
    full = torch.arange(float(rows * cols)).reshape(rows, cols)
    names = list(per_rank[0]["local"])
    return {
        "global": full,
        "placements": {
            name: {
                "owner": _owner_map(name, rows, cols, world_size),
                "local": [r["local"][name] for r in per_rank],
                "local shapes": [tuple(r["local"][name].shape) for r in per_rank],
            }
            for name in names
        },
        "full_tensor() correct": per_rank[0]["full_tensor() correct"],
        "redistribute": [
            {"from": src, "to": dst, **facts}
            for (src, dst), facts in per_rank[0]["redistribute"].items()
        ],
        "Replicate() -> Partial()": per_rank[0]["Replicate() -> Partial()"],
        "distribute_tensor of rank-specific data": per_rank[0][
            "distribute_tensor of rank-specific data"
        ],
        "placement predicates": {
            "Shard(0).is_shard()": Shard(0).is_shard(),
            "Shard(0).is_shard(dim=1)": Shard(0).is_shard(dim=1),
            "Replicate().is_replicate()": Replicate().is_replicate(),
            "Partial().is_partial()": Partial().is_partial(),
            "Partial('max').reduce_op": Partial("max").reduce_op,
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(dtensor_placements())
