"""Collectives: what each rank holds before and after

From torch-tour core/43, Distributed basics on gloo. Runs on its own; needs torch.

Generated from src/torch_tour/core/t43_distributed.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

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
import torch.distributed as dist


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


# Upper bound for one launch. It only matters when something is broken: a
# healthy launch of two workers takes one to two seconds, mostly importing torch.
_TIMEOUT = 90.0


def _attempt(call: Any) -> Any:
    """Run one experiment in a worker and turn an exception into text.

    An unsupported collective raises before anything is sent, on every rank
    alike, so the ranks stay in step and the next experiment can still run.
    """
    try:
        return call()
    except Exception as err:
        return f"{type(err).__name__}: {str(err).strip().splitlines()[0][:200]}"


def _failed(value: Any) -> bool:
    return isinstance(value, str) and "Error" in value.split(":")[0]


def collectives_worker(rank: int, world_size: int, length: int) -> dict[str, Any]:
    """Every collective once. Returns name -> (tensor before, tensor after)."""
    last = world_size - 1
    # Each rank's data starts at 10 * rank, so the origin of a value stays visible.
    mine = torch.arange(length, dtype=torch.float32) + 10 * rank
    chunks = [torch.arange(2, dtype=torch.float32) + 10 * r + rank for r in range(world_size)]
    out: dict[str, Any] = {}

    def broadcast():
        x = mine.clone()
        dist.broadcast(x, src=last)
        return mine, x

    def all_reduce():
        x = mine.clone()
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
        return mine, x

    def reduce():
        x = mine.clone()
        dist.reduce(x, dst=0, op=dist.ReduceOp.SUM)
        # Only dst holds the result. gloo uses the other ranks' tensors as
        # scratch space, so their content afterwards is not meaningful.
        return mine, x if rank == 0 else None

    def all_gather():
        slots = [torch.zeros(length) for _ in range(world_size)]
        dist.all_gather(slots, mine)
        return mine, torch.cat(slots)

    def all_gather_into_tensor():
        # One preallocated output instead of a list: no per-rank allocations.
        # gloo wants the concatenated (1-D) layout, not a stacked one.
        output = torch.zeros(world_size * length)
        dist.all_gather_into_tensor(output, mine)
        return mine, output

    def all_gather_single():
        # The name the 2.15 docs use for the same operation.
        output = torch.zeros(world_size * length)
        dist.all_gather_single(output, mine)
        return mine, output

    def gather():
        slots = [torch.zeros(length) for _ in range(world_size)] if rank == 0 else None
        dist.gather(mine, slots, dst=0)
        return mine, torch.cat(slots) if slots is not None else None

    def gather_single():
        output = torch.zeros(world_size * length) if rank == 0 else None
        dist.gather_single(mine, output, dst=0)
        return mine, output

    def scatter():
        pieces = [mine + 100 * r for r in range(world_size)] if rank == 0 else None
        received = torch.zeros(length)
        dist.scatter(received, pieces, src=0)
        return torch.cat(pieces) if pieces is not None else None, received

    def reduce_scatter():
        # Rank r receives the sum, over all ranks, of chunk r of their lists.
        received = torch.zeros(2)
        dist.reduce_scatter(received, chunks, op=dist.ReduceOp.SUM)
        return torch.cat(chunks), received

    def reduce_scatter_single():
        received = torch.zeros(2)
        dist.reduce_scatter_single(received, torch.cat(chunks))
        return torch.cat(chunks), received

    def all_to_all():
        # Chunk r of my list goes to rank r; I receive chunk `rank` of everyone's.
        received = [torch.zeros(2) for _ in range(world_size)]
        dist.all_to_all(received, chunks)
        return torch.cat(chunks), torch.cat(received)

    def all_to_all_single():
        received = torch.zeros(2 * world_size)
        dist.all_to_all_single(received, torch.cat(chunks))
        return torch.cat(chunks), received

    experiments = (
        broadcast,
        all_reduce,
        reduce,
        all_gather,
        all_gather_into_tensor,
        all_gather_single,
        gather,
        gather_single,
        scatter,
        reduce_scatter,
        reduce_scatter_single,
        all_to_all,
        all_to_all_single,
    )
    for experiment in experiments:
        out[experiment.__name__] = _attempt(experiment)
    # barrier exchanges no data: it returns once every rank has reached it.
    out["barrier"] = _attempt(lambda: dist.barrier(timeout=timedelta(seconds=30)))
    return out


COLLECTIVE_NOTES = {
    "broadcast": "src (the last rank) overwrites everyone's tensor",
    "all_reduce": "every rank ends with the elementwise sum",
    "reduce": "only dst (rank 0) holds the sum",
    "all_gather": "every rank gets every rank's tensor, as a list",
    "all_gather_into_tensor": "the same, into one preallocated tensor",
    "all_gather_single": "2.15 docs name for all_gather_into_tensor",
    "gather": "only dst (rank 0) gets everyone's tensor",
    "gather_single": "gather into one preallocated tensor",
    "scatter": "src (rank 0) hands a different piece to each rank",
    "reduce_scatter": "rank r gets the sum of everyone's chunk r",
    "reduce_scatter_single": "the same, from one tensor instead of a list",
    "all_to_all": "chunk r of each rank's list travels to rank r",
    "all_to_all_single": "the same, from one tensor instead of a list",
    "barrier": "no data; returns when every rank has arrived",
}


def collectives(world_size: int = 2, length: int = 3) -> dict[str, Any]:
    """Run every collective on `world_size` processes and return, per operation,
    each rank's tensor before and after. Operations gloo lacks are listed with
    the error they raise."""
    per_rank = launch(collectives_worker, world_size, (length,), timeout=_TIMEOUT)
    operations: dict[str, Any] = {}
    unsupported: dict[str, str] = {}
    for name, note in COLLECTIVE_NOTES.items():
        outcomes = [result[name] for result in per_rank]
        if _failed(outcomes[0]):
            unsupported[name] = outcomes[0]
        elif name == "barrier":
            operations[name] = {"note": note, "before": [], "after": []}
        else:
            # None marks a rank that contributes or receives nothing in this call.
            operations[name] = {
                "note": note,
                "before": [pair[0] for pair in outcomes],
                "after": [pair[1] for pair in outcomes],
            }
    return {"world_size": world_size, "operations": operations, "unsupported": unsupported}


if __name__ == "__main__":
    from pprint import pprint

    pprint(collectives())
