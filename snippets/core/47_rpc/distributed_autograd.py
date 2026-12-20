"""Distributed autograd and DistributedOptimizer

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
import torch.distributed.autograd as dist_autograd
import torch.distributed.rpc as rpc
from torch import nn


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


try:
    from torch.distributed.optim import DistributedOptimizer
except ImportError:
    # Builds without RPC (Windows) do not define it; every demo is then
    # skipped through TOPIC.requires, so the name is never used there.
    DistributedOptimizer = None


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


class Head(nn.Module):
    """The second half of the model; it lives on worker 1."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 1)
        generator = torch.Generator().manual_seed(4)
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.5)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.linear(h)

    def parameter_rrefs(self) -> list[rpc.RRef]:
        # The optimizer on worker 0 needs references to these parameters.
        return [rpc.RRef(p) for p in self.parameters()]


def _body() -> nn.Linear:
    body = nn.Linear(3, 4)
    generator = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for parameter in body.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.5)
    return body


def _split_data() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(5)
    x = torch.randn(16, 3, generator=generator)
    return x, x.sum(dim=1, keepdim=True).sin()


def head_loss(head: rpc.RRef, h: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Runs on the head's owner: the loss stays there and is used through an RRef."""
    return nn.functional.mse_loss(head.local_value()(h), y)


def autograd_worker(rank: int, world_size: int, port: int, steps: int, lr: float) -> dict[str, Any]:
    """Worker 0 owns the body, worker 1 the head; train across both."""
    out: dict[str, Any] = {}
    with _rpc_worker(rank, world_size, port):
        if rank != 0:
            return out
        body = _body()
        head = rpc.remote("worker1", Head)
        x, y = _split_data()
        # One optimizer for parameters on both workers: each step() runs a
        # local optimizer on every owner. (Internally it builds TorchScript
        # functional optimizers and warns that this support is deprecated.)
        optimizer = DistributedOptimizer(
            torch.optim.SGD,
            [rpc.RRef(p) for p in body.parameters()] + head.rpc_sync().parameter_rrefs(),
            lr=lr,
        )
        losses = []
        for _ in range(steps):
            # A context collects the autograd pieces recorded on every worker
            # during this forward, and the gradients of this backward.
            with dist_autograd.context() as context_id:
                h = torch.tanh(body(x))
                prediction = head.rpc_sync().forward(h)
                loss = nn.functional.mse_loss(prediction, y)
                # Backward crosses to worker 1 and back, following the RPCs.
                dist_autograd.backward(context_id, [loss])
                grads = dist_autograd.get_gradients(context_id)
                optimizer.step(context_id)
                losses.append(loss.item())
        out["losses"] = losses
        out["gradients held in the context on worker 0"] = [tuple(g.shape) for g in grads.values()]
        # Distributed autograd does not touch .grad: gradients live in the context.
        out["body.weight.grad"] = repr(body.weight.grad)
        with dist_autograd.context() as context_id:
            # The loss can also stay on worker 1; RRef.backward starts the
            # backward pass from there.
            loss_rref = rpc.remote("worker1", head_loss, args=(head, torch.tanh(body(x)), y))
            loss_rref.backward(context_id)
            out["RRef.backward: gradients on worker 0"] = len(
                dist_autograd.get_gradients(context_id)
            )
    return out


def distributed_autograd(steps: int = 20, lr: float = 0.2) -> dict[str, Any]:
    """Train a model whose two layers live in two processes, and compare the
    losses with the same model trained in one process."""
    result = _launch(autograd_worker, 2, steps, lr)[0]
    # The single-process reference: identical initial weights and data.
    body, head = _body(), Head()
    model = nn.Sequential(body, nn.Tanh(), head)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    x, y = _split_data()
    reference = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(model(x), y)
        loss.backward()
        optimizer.step()
        reference.append(loss.item())
    result["reference losses"] = reference
    result["max loss difference to one process"] = max(
        abs(a - b) for a, b in zip(result["losses"], reference, strict=True)
    )
    return result


if __name__ == "__main__":
    from pprint import pprint

    pprint(distributed_autograd())
