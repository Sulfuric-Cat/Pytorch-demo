"""Errors and timeouts

From torch-tour core/47, RPC framework. Runs on its own; needs torch.

Generated from src/torch_tour/core/t47_rpc.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import multiprocessing
import multiprocessing.connection
import os
import pickle
import socket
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
import torch.distributed.rpc as rpc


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


_TIMEOUT = 120.0


# Default deadline of every call. Short enough that a lost peer is an error
# within seconds, long enough for a busy machine.
_RPC_TIMEOUT = 30.0


@contextlib.contextmanager
def _rpc_worker(rank: int, world_size: int, port: int, threads: int = 4) -> Iterator[Any]:
    """init_rpc on entry, shutdown on exit.

    RPC sets up its own connections, so these processes are started without
    a gloo process group. Every worker must call init_rpc with the same
    address; it returns once all of them have joined.
    """
    options = rpc.TensorPipeRpcBackendOptions(
        # An explicit IPv4 address: "localhost" may resolve to IPv6 first.
        init_method=f"tcp://127.0.0.1:{port}",
        # Threads that run incoming calls. A call that blocks waiting for
        # another call occupies one; too few threads can then deadlock.
        num_worker_threads=threads,
        rpc_timeout=_RPC_TIMEOUT,
        # Plain TCP only. By default TensorPipe also sets up its InfiniBand and
        # shared-memory transports, and on a host with an InfiniBand device it
        # cannot use (GitHub's Linux runners) init_rpc then fails in
        # makeIbvAddress. For CPU tensors between local processes TCP is enough.
        _transports=["uv"],
    )
    rpc.init_rpc(f"worker{rank}", rank=rank, world_size=world_size, rpc_backend_options=options)
    finished = False
    try:
        yield options
        finished = True
    finally:
        # graceful=True waits until every worker is done, so nobody leaves
        # while others may still call it. After an error the others may never
        # get there, so this worker leaves without waiting.
        rpc.shutdown(graceful=finished)


def _require_rpc() -> None:
    if not rpc.is_available():
        raise Unavailable(
            "torch.distributed.rpc is not available in this build (it is not built for Windows)."
        )


def _launch(worker: Any, world_size: int, *args: Any) -> list[Any]:
    """Start the RPC workers: spawned processes, no process group, a free port."""
    _require_rpc()
    # backend=None: the launcher only starts and supervises the processes
    # (timeout, cleanup); each worker calls init_rpc itself.
    return launch(worker, world_size, (free_port(), *args), backend=None, timeout=_TIMEOUT)


def sleep_for(seconds: float) -> float:
    time.sleep(seconds)
    return seconds


def refuse(value: int) -> int:
    if value < 0:
        raise ValueError(f"negative input {value} is not allowed")
    return value


def errors_worker(
    rank: int, world_size: int, port: int, sleep: float, timeout: float
) -> dict[str, Any]:
    """Worker 0 provokes a remote exception and a timeout."""
    out: dict[str, Any] = {}
    with _rpc_worker(rank, world_size, port):
        if rank != 0:
            return out
        try:
            rpc.rpc_sync("worker1", refuse, args=(-1,))
        except ValueError as err:
            # The callee's exception type comes back, its message carries the
            # remote traceback.
            lines = str(err).splitlines()
            out["remote exception type"] = type(err).__name__
            out["first lines of the message"] = lines[:2]
        future = rpc.rpc_async("worker1", refuse, args=(-2,))
        try:
            future.wait()
        except ValueError:
            out["rpc_async: raised at wait()"] = True
        start = time.monotonic()
        try:
            rpc.rpc_sync("worker1", sleep_for, args=(sleep,), timeout=timeout)
            out[f"rpc_sync(timeout={timeout})"] = "returned"
        except RuntimeError as err:
            out[f"rpc_sync(timeout={timeout})"] = f"RuntimeError: {str(err).split(' and ')[0]}"
        out["seconds until the caller gave up"] = round(time.monotonic() - start, 2)
        # The deadline only stops the waiting; the callee finishes its work,
        # and the graceful shutdown below waits for it.
        out["rpc_sync without timeout (uses rpc_timeout)"] = rpc.rpc_sync(
            "worker1", sleep_for, args=(0.05,)
        )
    return out


def rpc_errors(sleep: float = 1.5, timeout: float = 0.5) -> dict[str, Any]:
    """What the caller sees when the callee raises, and when it is too slow."""
    if timeout >= sleep:
        raise ValueError("choose timeout < sleep to see the timeout")
    # Only worker 0 reports; worker 1 is the callee.
    return _launch(errors_worker, 2, sleep, timeout)[0]


if __name__ == "__main__":
    from pprint import pprint

    pprint(rpc_errors())
