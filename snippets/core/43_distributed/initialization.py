"""init_process_group: tcp, file, env and store

From torch-tour core/43, Distributed basics on gloo. Runs on its own; needs torch.

Generated from src/torch_tour/core/t43_distributed.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import multiprocessing
import multiprocessing.connection
import os
import pickle
import socket
import sys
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


def free_port(host: str = "127.0.0.1") -> int:
    """A TCP port that is free right now on `host`.

    Binding to port 0 lets the operating system choose. The port is not
    reserved, so use it immediately; a fixed port would collide as soon as two
    demos or test runs overlap. The explicit IPv4 address avoids "localhost",
    which may resolve to IPv6 first and fail where IPv6 is disabled.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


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


# TCPStore defaults to a libuv-based server, which torch's Windows build does
# not include ("use_libuv was requested but PyTorch was built without libuv
# support"). The store init_process_group makes works there; one built
# directly needs use_libuv=False.
_LIBUV = sys.platform != "win32"


def _attempt(call: Any) -> Any:
    """Run one experiment in a worker and turn an exception into text.

    An unsupported collective raises before anything is sent, on every rank
    alike, so the ranks stay in step and the next experiment can still run.
    """
    try:
        return call()
    except Exception as err:
        return f"{type(err).__name__}: {str(err).strip().splitlines()[0][:200]}"


def _by_rank(per_rank: list[dict[str, Any]], label: str = "call") -> list[dict[str, Any]]:
    """Turn one dict per rank into one row per key with a column per rank,
    which reads better than a wide table with one row per rank."""
    keys = list(dict.fromkeys(key for result in per_rank for key in result))
    return [
        {label: key, **{f"rank {r}": res.get(key, "") for r, res in enumerate(per_rank)}}
        for key in keys
    ]


def initialization_worker(
    rank: int, world_size: int, method: str, port: int, path: str
) -> dict[str, Any]:
    """Join the default group in one of the four documented ways, then leave it."""
    facts: dict[str, Any] = {"is_initialized() before": dist.is_initialized()}
    limit = timedelta(seconds=60)
    if method == "tcp":
        # Rank 0 opens a TCPStore on this address; the others connect to it.
        url = f"tcp://127.0.0.1:{port}"
        dist.init_process_group(
            "gloo", init_method=url, rank=rank, world_size=world_size, timeout=limit
        )
    elif method == "file":
        # A file every process can see and lock. It must not exist beforehand:
        # a stale file from an earlier run makes the new group read old addresses.
        url = Path(path).as_uri()
        dist.init_process_group(
            dist.Backend.GLOO, init_method=url, rank=rank, world_size=world_size, timeout=limit
        )
    elif method == "env":
        # The default, "env://": this is what torchrun sets for every worker.
        os.environ.update(
            MASTER_ADDR="127.0.0.1",
            MASTER_PORT=str(port),
            RANK=str(rank),
            WORLD_SIZE=str(world_size),
        )
        dist.init_process_group("gloo", timeout=limit)
    else:
        # An explicit store: the caller owns the rendezvous. `store` and
        # `init_method` are mutually exclusive.
        store = dist.TCPStore("127.0.0.1", port, world_size, rank == 0, limit, use_libuv=_LIBUV)
        dist.init_process_group(
            "gloo", store=store, rank=rank, world_size=world_size, timeout=limit
        )
    facts["is_initialized() after init"] = dist.is_initialized()
    facts["get_rank()"] = dist.get_rank()
    facts["get_world_size()"] = dist.get_world_size()
    facts["get_backend()"] = dist.get_backend()
    facts["get_backend_config()"] = dist.get_backend_config()
    facts["get_pg_count()"] = dist.get_pg_count()
    # LOCAL_RANK is set by torchrun; other launchers need the fallback.
    facts["get_node_local_rank(fallback_rank=rank)"] = dist.get_node_local_rank(fallback_rank=rank)
    # The timeout given at init can be changed later, for all future operations.
    dist.set_timeout(timedelta(seconds=30))
    ones = torch.ones(1)
    dist.all_reduce(ones)
    facts["all_reduce(ones(1))"] = ones.item()
    dist.destroy_process_group()
    facts["is_initialized() after destroy"] = dist.is_initialized()
    facts["get_rank() after destroy"] = _attempt(dist.get_rank)
    return facts


def initialization(method: str = "tcp", world_size: int = 2) -> list[dict[str, Any]]:
    """Form the default process group with the chosen rendezvous `method`.

    All four end in the same state. They differ in how a process learns where
    the others are: a TCP address of rank 0, a shared file, environment
    variables, or a store object you built yourself.
    """
    if method not in ("tcp", "file", "env", "store"):
        raise ValueError("method must be one of: tcp, file, env, store")
    with tempfile.TemporaryDirectory() as tmp:
        # backend=None: the launcher only starts the processes, the worker
        # initializes the group itself because that is the subject here.
        # A free port is found at launch time; a fixed one (the docs use 23456
        # and 29500) collides when two runs overlap.
        results = launch(
            initialization_worker,
            world_size,
            (method, free_port(), str(Path(tmp) / "rendezvous")),
            backend=None,
            timeout=_TIMEOUT,
        )
    return _by_rank(results)


if __name__ == "__main__":
    from pprint import pprint

    pprint(initialization())
