"""Point-to-point messages and async handles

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


def _by_rank(per_rank: list[dict[str, Any]], label: str = "call") -> list[dict[str, Any]]:
    """Turn one dict per rank into one row per key with a column per rank,
    which reads better than a wide table with one row per rank."""
    keys = list(dict.fromkeys(key for result in per_rank for key in result))
    return [
        {label: key, **{f"rank {r}": res.get(key, "") for r, res in enumerate(per_rank)}}
        for key in keys
    ]


def point_to_point_worker(rank: int, world_size: int) -> dict[str, Any]:
    """Blocking and non-blocking messages between two specific ranks."""
    out: dict[str, Any] = {}
    right, left = (rank + 1) % world_size, (rank - 1) % world_size

    # --- send / recv: blocking, between rank 0 and rank 1 ---
    if rank == 0:
        dist.send(torch.arange(3.0), dst=1, tag=7)
        out["send / recv (tag=7)"] = "sent [0.0, 1.0, 2.0] to rank 1"
    elif rank == 1:
        buffer = torch.zeros(3)
        # recv fills a preallocated tensor: shape and dtype must match the
        # sender's, nothing checks that for you. It returns the sender's rank.
        sender = dist.recv(buffer, src=0, tag=7)
        out["send / recv (tag=7)"] = f"received {buffer.tolist()} from rank {sender}"

    # --- isend / irecv: every rank passes a tensor to its right neighbour ---
    # With blocking send in a ring, every rank would wait for its neighbour to
    # receive while that neighbour is itself stuck in send: a deadlock. The
    # non-blocking calls return a Work handle at once.
    outgoing = torch.full((2,), float(rank))
    incoming = torch.zeros(2)
    send_work = dist.isend(outgoing, dst=right)
    recv_work = dist.irecv(incoming, src=left)
    send_work.wait()
    recv_work.wait()
    out["isend/irecv ring: received"] = f"{incoming.tolist()} from rank {left}"
    out["handle type"] = type(recv_work).__name__
    out["is_completed() after wait()"] = recv_work.is_completed()

    # --- batch_isend_irecv: the same ring as one batch of P2POp ---
    outgoing = torch.full((2,), 100.0 + rank)
    incoming = torch.zeros(2)
    ops = [dist.P2POp(dist.isend, outgoing, right), dist.P2POp(dist.irecv, incoming, left)]
    for work in dist.batch_isend_irecv(ops):
        work.wait()
    out["batch_isend_irecv: received"] = incoming.tolist()

    # --- Python objects instead of tensors (pickled, so only for small metadata) ---
    if rank == 0:
        dist.send_object_list(["config", 12, {"lr": 0.1}], dst=1)
        out["send_object_list / recv_object_list"] = "sent 3 objects to rank 1"
    elif rank == 1:
        objects: list[Any] = [None, None, None]
        dist.recv_object_list(objects, src=0)
        out["send_object_list / recv_object_list"] = f"received {objects}"

    # --- async_op=True on a collective returns the same kind of handle ---
    x = torch.arange(4.0) + rank
    work = dist.all_reduce(x, async_op=True)
    # wait() blocks until the result is in `x`; reading x before that is a race.
    work.wait()
    out["all_reduce(async_op=True)"] = f"{type(work).__name__}, result {x.tolist()}"
    y = torch.arange(4.0) + rank
    future = dist.all_reduce(y, async_op=True).get_future()
    future.wait()
    out["get_future()"] = f"{type(future).__module__}.{type(future).__name__}, done={future.done()}"

    return out


def send_to_self_worker(rank: int, world_size: int) -> str:
    """Try an isend to this worker's own rank."""
    dist.isend(torch.ones(1), dst=rank).wait()
    return "worked"


def point_to_point(world_size: int = 2) -> list[dict[str, Any]]:
    """send/recv, isend/irecv in a ring, batched P2P, object lists, and the
    `Work` handle that `async_op=True` returns."""
    # The launcher's timeout matters most here: a recv whose matching send never
    # happens blocks forever, and only the parent can end that.
    per_rank = launch(point_to_point_worker, world_size, timeout=_TIMEOUT)
    rows = _by_rank(per_rank, label="experiment")
    # Sending to yourself is not something gloo supports. It runs in its own
    # one-rank job because the failure is platform dependent: an error on
    # Linux, and on Windows the worker process may crash outright.
    try:
        outcome = str(launch(send_to_self_worker, 1, timeout=_TIMEOUT)[0])
    except WorkerError as err:
        outcome = _first_error_line(str(err))
    rows.append({"experiment": "isend(dst=own rank), alone in a 1-rank job", "rank 0": outcome})
    return rows


def _first_error_line(report: str) -> str:
    """The most telling line of a WorkerError: the exception, or the exit code."""
    lines = [line.strip() for line in report.splitlines() if line.strip()]
    for line in reversed(lines):
        if "Error" in line.split(":")[0] or line.startswith("exited with code"):
            return line[:200]
    return lines[-1][:200] if lines else report


if __name__ == "__main__":
    from pprint import pprint

    pprint(point_to_point())
