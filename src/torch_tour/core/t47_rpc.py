"""core/47 · RPC framework.

torch.distributed.rpc lets one process call functions in another, hold
references to objects that live elsewhere (RRef), and run autograd and an
optimizer across those boundaries. It suits models that do not fit the
"same program on every rank" pattern: parameter servers, or a model split by
hand between workers. The docs describe it as stable and in maintenance mode;
it is not available on Windows.

Docs: https://docs.pytorch.org/docs/2.15/rpc.html
      https://docs.pytorch.org/docs/2.15/rpc/rref.html
      https://docs.pytorch.org/docs/2.15/rpc/distributed_autograd.html
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Iterator
from typing import Any

import torch
import torch.distributed.autograd as dist_autograd
import torch.distributed.rpc as rpc
from torch import nn
from torch.distributed.rpc.functions import async_execution

from torch_tour import parallel
from torch_tour.env import Unavailable
from torch_tour.registry import Api, Topic, demo

try:
    from torch.distributed.optim import DistributedOptimizer
except ImportError:
    # Builds without RPC (Windows) do not define it; every demo is then
    # skipped through TOPIC.requires, so the name is never used there.
    DistributedOptimizer = None

_RPC = "torch.distributed.rpc"


def _m(name: str) -> Api:
    """Every API of this topic carries the docs' maintenance label."""
    return Api(name, stability="maintenance")


TOPIC = Topic(
    id="core/47",
    title="RPC framework",
    summary=(
        "Remote calls between processes (rpc_sync, rpc_async, remote), references to remote "
        "objects (RRef), non-blocking server functions, error and timeout handling, a "
        "parameter server, and distributed autograd with DistributedOptimizer on a model "
        "split across two workers."
    ),
    apis=(
        _m(f"{_RPC}.init_rpc"),
        _m(f"{_RPC}.shutdown"),
        _m(f"{_RPC}.is_available"),
        _m(f"{_RPC}.TensorPipeRpcBackendOptions"),
        _m(f"{_RPC}.TensorPipeRpcBackendOptions.init_method"),
        _m(f"{_RPC}.TensorPipeRpcBackendOptions.num_worker_threads"),
        _m(f"{_RPC}.TensorPipeRpcBackendOptions.rpc_timeout"),
        _m(f"{_RPC}.BackendType"),
        _m(f"{_RPC}.rpc_sync"),
        _m(f"{_RPC}.rpc_async"),
        _m(f"{_RPC}.remote"),
        _m(f"{_RPC}.get_worker_info"),
        _m(f"{_RPC}.WorkerInfo"),
        _m(f"{_RPC}.WorkerInfo.id"),
        _m(f"{_RPC}.WorkerInfo.name"),
        _m(f"{_RPC}.PyRRef"),
        _m(f"{_RPC}.PyRRef.owner"),
        _m(f"{_RPC}.PyRRef.owner_name"),
        _m(f"{_RPC}.PyRRef.is_owner"),
        _m(f"{_RPC}.PyRRef.confirmed_by_owner"),
        _m(f"{_RPC}.PyRRef.to_here"),
        _m(f"{_RPC}.PyRRef.local_value"),
        _m(f"{_RPC}.PyRRef.rpc_sync"),
        _m(f"{_RPC}.PyRRef.rpc_async"),
        _m(f"{_RPC}.PyRRef.remote"),
        _m(f"{_RPC}.PyRRef.backward"),
        _m(f"{_RPC}.functions.async_execution"),
        _m("torch.distributed.autograd.context"),
        _m("torch.distributed.autograd.backward"),
        _m("torch.distributed.autograd.get_gradients"),
        _m("torch.distributed.optim.DistributedOptimizer"),
        _m("torch.distributed.optim.DistributedOptimizer.step"),
        Api("torch.futures.wait_all"),
    ),
    requires=("rpc",),
    docs=(
        "https://docs.pytorch.org/tutorials/intermediate/rpc_tutorial.html",
        "https://docs.pytorch.org/tutorials/intermediate/rpc_param_server_tutorial.html",
        "https://docs.pytorch.org/tutorials/intermediate/rpc_async_execution.html",
    ),
)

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
    return parallel.launch(
        worker, world_size, (parallel.free_port(), *args), backend=None, timeout=_TIMEOUT
    )


# ---------------------------------------------------------------------------
# Functions and classes that are called remotely. They must be importable by
# name in the callee, so they live at module level.
# ---------------------------------------------------------------------------


def add(a: torch.Tensor, b: float) -> torch.Tensor:
    return a + b


def whoami() -> str:
    return rpc.get_worker_info().name


class Counter:
    """A stateful object that lives on its owner and is used through an RRef."""

    def __init__(self, start: int = 0) -> None:
        self.value = start

    def increment(self, by: int) -> int:
        self.value += by
        return self.value


def read_owned_counter(counter: rpc.RRef) -> list[Any]:
    """Runs on the owner: there local_value() hands out the object itself."""
    return [counter.is_owner(), counter.local_value().value]


@async_execution
def add_then_scale(caller: str, x: torch.Tensor) -> torch.futures.Future:
    """Asks `caller` to add 1, then multiplies by 10, without blocking a thread.

    A plain function would have to wait() for the inner call and hold one of
    this worker's threads meanwhile. With async_execution it returns the
    Future at once, and RPC sends the reply when the Future completes.
    """
    return rpc.rpc_async(caller, add, args=(x, 1.0)).then(lambda done: done.wait() * 10)


def sleep_for(seconds: float) -> float:
    time.sleep(seconds)
    return seconds


def refuse(value: int) -> int:
    if value < 0:
        raise ValueError(f"negative input {value} is not allowed")
    return value


# ---------------------------------------------------------------------------
# Calls and references
# ---------------------------------------------------------------------------


def calls_worker(rank: int, world_size: int, port: int) -> dict[str, Any]:
    """Worker 0 calls worker 1 in every way the API offers."""
    out: dict[str, Any] = {}
    with _rpc_worker(rank, world_size, port) as options:
        if rank != 0:
            # Worker 1 only serves; shutdown waits until worker 0 is done.
            return out
        # A WorkerInfo: the name given to init_rpc and the rank as id. Calls
        # accept either the name or the WorkerInfo.
        info = rpc.get_worker_info("worker1")
        out["get_worker_info('worker1')"] = f"name={info.name}, id={info.id}"
        out["options"] = {
            "init_method": options.init_method,
            "num_worker_threads": options.num_worker_threads,
            "rpc_timeout (s)": options.rpc_timeout,
            "backend": str(rpc.BackendType.TENSORPIPE),
        }
        calls: list[dict[str, Any]] = []

        def note(label: str, result: Any, remote: bool = True) -> None:
            # remote=False: answered on worker 0 without sending a message.
            calls.append({"call": label, "result": result, "sends a message": remote})

        # Blocks until worker 1 has run add and sent the result back.
        note(
            "rpc_sync('worker1', add, (ones(2), 3))",
            rpc.rpc_sync(info, add, args=(torch.ones(2), 3.0)),
        )
        note("rpc_sync('worker1', whoami)", rpc.rpc_sync("worker1", whoami))
        # Returns at once; the Future completes when the reply arrives, so
        # several calls can be in flight together.
        futures = [rpc.rpc_async("worker1", add, args=(torch.tensor(i), 0.5)) for i in range(3)]
        note(
            "type(rpc_async(...))",
            f"{type(futures[0]).__module__}.{type(futures[0]).__name__}",
            False,
        )
        note(
            "torch.futures.wait_all(three rpc_async)",
            [f.item() for f in torch.futures.wait_all(futures)],
        )
        # remote() creates the object on worker 1 and returns a reference
        # (rpc.RRef, documented as PyRRef) right away.
        counter = rpc.remote("worker1", Counter, args=(10,))
        note("rref.owner(), owner_name()", f"{counter.owner().name}, {counter.owner_name()}", False)
        note("rref.is_owner() on worker0", counter.is_owner(), False)
        # The proxies run a method on the owner: synchronously, as a Future,
        # or as a new remote value (another RRef).
        note("rref.rpc_sync().increment(1)", counter.rpc_sync().increment(1))
        note("rref.rpc_async().increment(2).wait()", counter.rpc_async().increment(2).wait())
        note("rref.remote().increment(3).to_here()", counter.remote().increment(3).to_here())
        # to_here() copies the object (pickled) to the caller.
        copy_here = counter.to_here()
        note("rref.to_here().value (a copy)", copy_here.value)
        note("rref.confirmed_by_owner()", counter.confirmed_by_owner(), False)
        try:
            counter.local_value()
            note("rref.local_value() on a user", "worked", False)
        except RuntimeError as err:
            text = str(err)
            note("rref.local_value() on a user", f"RuntimeError: {text[text.find('can') :]}", False)
        # Passing the RRef to its owner turns it back into the object there.
        note(
            "rpc_sync(owner, read_owned_counter, (rref,))",
            rpc.rpc_sync("worker1", read_owned_counter, args=(counter,)),
        )
        local = rpc.RRef(Counter(5))
        note("rpc.RRef(Counter(5)).is_owner()", local.is_owner(), False)
        # worker0 -> worker1 -> worker0 -> worker1 reply: a nested call.
        note(
            "rpc_sync('worker1', add_then_scale, ('worker0', 1.0))",
            rpc.rpc_sync("worker1", add_then_scale, args=("worker0", torch.tensor(1.0))).item(),
        )
        out["calls"] = calls
        out["is_available()"] = rpc.is_available()
    return out


@demo("Remote calls and remote references", slow=True)
def rpc_calls() -> dict[str, Any]:
    """Two workers; worker 0 calls functions on worker 1, creates an object
    there and uses it through an RRef."""
    # Worker 1 has nothing to report; its job is to answer.
    result = _launch(calls_worker, 2)[0]
    calls = result["calls"]
    # A diagram of the conversation, in call order.
    sequence = []
    for row in calls:
        if not row["sends a message"]:
            # Answered locally from what the RRef already knows: a note, no arrow.
            sequence.append({"from": "worker0", "to": "worker0", "label": row["call"]})
            continue
        sequence.append({"from": "worker0", "to": "worker1", "label": row["call"]})
        sequence.append(
            {"from": "worker1", "to": "worker0", "label": str(row["result"])[:40], "reply": True}
        )
    result["sequence"] = sequence
    return result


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


@demo("Errors and timeouts", slow=True, fast={"sleep": 0.6, "timeout": 0.2})
def rpc_errors(sleep: float = 1.5, timeout: float = 0.5) -> dict[str, Any]:
    """What the caller sees when the callee raises, and when it is too slow."""
    if timeout >= sleep:
        raise ValueError("choose timeout < sleep to see the timeout")
    # Only worker 0 reports; worker 1 is the callee.
    return _launch(errors_worker, 2, sleep, timeout)[0]


# ---------------------------------------------------------------------------
# Parameter server
# ---------------------------------------------------------------------------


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
        parallel.report({"kind": "step", "rank": rank, "step": step + 1, "loss": losses[-1]})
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


@demo(
    "A parameter server with synchronous batched updates",
    slow=True,
    fast={"trainers": 2, "steps": 5},
)
def parameter_server(trainers: int = 2, steps: int = 30, lr: float = 0.1):
    """One server and `trainers` trainers fit a linear regression. Yields one
    record per trainer and step, then a summary that compares the result with
    full-batch SGD in one process."""
    _require_rpc()
    finals: dict[int, Any] = {}
    port = parallel.free_port()
    events = parallel.stream(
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


# ---------------------------------------------------------------------------
# Distributed autograd and DistributedOptimizer
# ---------------------------------------------------------------------------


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


@demo("Distributed autograd and DistributedOptimizer", slow=True, fast={"steps": 4})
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
