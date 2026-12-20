"""A parameter server with synchronous batched updates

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
from torch import nn
from torch.distributed.rpc.functions import async_execution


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


def _regression(rank: int, size: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """Each trainer's own data: y = 2 x0 - 3 x1 + 1 plus a little noise."""
    generator = torch.Generator().manual_seed(rank)
    x = torch.randn(size, 2, generator=generator)
    y = x @ torch.tensor([[2.0], [-3.0]]) + 1 + 0.1 * torch.randn(size, 1, generator=generator)
    return x, y


def _start_model() -> nn.Linear:
    model = nn.Linear(2, 1)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    return model


class ParameterServer:
    """Holds the model; applies one update when every trainer has sent its gradient."""

    def __init__(self, trainers: int, lr: float) -> None:
        self.model, self.trainers, self.lr = _start_model(), trainers, lr
        self.lock = threading.Lock()
        self.received = 0
        self.next_parameters = torch.futures.Future()

    def parameters(self) -> list[torch.Tensor]:
        return [p.detach().clone() for p in self.model.parameters()]

    @staticmethod
    @async_execution
    def update_and_fetch(server: rpc.RRef, grads: list[torch.Tensor]) -> torch.futures.Future:
        """Add one trainer's gradient; reply with new parameters after the last one.

        Without async_execution each waiting trainer would hold one of the
        server's threads; with it, the replies simply wait in a Future.
        """
        self = server.local_value()
        with self.lock:
            for parameter, grad in zip(self.model.parameters(), grads, strict=True):
                parameter.grad = grad if parameter.grad is None else parameter.grad + grad
            self.received += 1
            reply = self.next_parameters
            if self.received == self.trainers:
                with torch.no_grad():
                    for parameter in self.model.parameters():
                        # The mean of the trainers' gradients: one SGD step on
                        # the union of their batches.
                        parameter -= self.lr * parameter.grad / self.trainers
                        parameter.grad = None
                self.received = 0
                self.next_parameters = torch.futures.Future()
                reply.set_result(self.parameters())
        return reply


def run_trainer(server: rpc.RRef, steps: int) -> list[float]:
    """Runs on a trainer, started by the server's worker through rpc_async."""
    rank = rpc.get_worker_info().id
    x, y = _regression(rank)
    model = _start_model()
    # The first parameters come from the server through the RRef proxy.
    current = server.rpc_sync().parameters()
    losses = []
    for step in range(steps):
        with torch.no_grad():
            for parameter, value in zip(model.parameters(), current, strict=True):
                parameter.copy_(value)
        model.zero_grad()
        loss = nn.functional.mse_loss(model(x), y)
        loss.backward()
        losses.append(loss.item())
        report({"kind": "step", "rank": rank, "step": step + 1, "loss": losses[-1]})
        grads = [p.grad for p in model.parameters()]
        current = rpc.rpc_sync(
            server.owner(), ParameterServer.update_and_fetch, args=(server, grads)
        )
    return losses


def parameter_server_worker(
    rank: int, world_size: int, port: int, steps: int, lr: float
) -> dict[str, Any]:
    """Rank 0 is the server and drives the trainers; the others only serve."""
    out: dict[str, Any] = {}
    # Enough threads that every trainer's waiting call can be received.
    with _rpc_worker(rank, world_size, port, threads=max(4, 2 * world_size)):
        if rank == 0:
            server = rpc.RRef(ParameterServer(world_size - 1, lr))
            futures = [
                rpc.rpc_async(f"worker{r}", run_trainer, args=(server, steps))
                for r in range(1, world_size)
            ]
            torch.futures.wait_all(futures)
            out["final parameters"] = server.local_value().parameters()
    return out


def parameter_server(trainers: int = 2, steps: int = 30, lr: float = 0.1):
    """One server and `trainers` trainers fit a linear regression. Yields one
    record per trainer and step, then a summary that compares the result with
    full-batch SGD in one process."""
    _require_rpc()
    finals: dict[int, Any] = {}
    port = free_port()
    events = stream(
        parameter_server_worker, trainers + 1, (port, steps, lr), backend=None, timeout=_TIMEOUT
    )
    for event in events:
        if event.final:
            finals[event.rank] = event.value
        else:
            yield event.value
    # The same updates in one process: SGD on the concatenated trainer data,
    # because the server averages equally sized gradients.
    data = [_regression(r) for r in range(1, trainers + 1)]
    x, y = torch.cat([d[0] for d in data]), torch.cat([d[1] for d in data])
    model = _start_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    reference = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(model(x), y)
        loss.backward()
        optimizer.step()
        reference.append(loss.item())
    final = finals[0]["final parameters"]
    yield {
        "kind": "summary",
        "learned weight": final[0].tolist(),
        "learned bias": final[1].tolist(),
        "max difference to one-process SGD": max(
            float((a - b.detach()).abs().max())
            for a, b in zip(final, model.parameters(), strict=True)
        ),
        "reference losses": reference,
    }


if __name__ == "__main__":
    from pprint import pprint

    # The demo is a generator: it yields as it goes. Print the last result.
    *_, result = parameter_server()
    pprint(result)
