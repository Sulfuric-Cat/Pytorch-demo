"""Operations on DTensors equal the single-process result

From torch-tour core/45, DeviceMesh, DTensor and FSDP2. Runs on its own; needs torch.

Generated from src/torch_tour/core/t45_dtensor_fsdp.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import io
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
import torch.distributed.tensor as dt
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
from torch.distributed.tensor.debug import CommDebugMode, visualize_sharding
from torch.distributed.tensor.experimental import implicit_replication, local_map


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


def _data(*shape: int, seed: int) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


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


def ops_worker(rank: int, world_size: int) -> dict[str, Any]:
    """Arithmetic, autograd, helpers and factory functions on a 1-D CPU mesh."""
    mesh = init_device_mesh("cpu", (world_size,))
    a_full, w_full = _data(8, 4, seed=1), _data(4, 3, seed=2)
    a = distribute_tensor(a_full, mesh, [Shard(0)]).requires_grad_()
    w = distribute_tensor(w_full, mesh, [Replicate()]).requires_grad_()
    out: dict[str, Any] = {}
    mode = CommDebugMode()
    with mode:
        # Row-sharded @ replicated needs no communication: each rank multiplies
        # its own rows. The sum over all rows leaves a Partial on every rank.
        product = torch.tanh(a @ w)
        total = product.sum()
        loss = total.full_tensor()
    out["(a @ w) placements"] = str(product.placements)
    out["sum() placements"] = str(total.placements)
    out["collectives in forward"] = _comms(mode)
    out["collectives in forward (get_total_counts)"] = mode.get_total_counts()
    loss.backward()
    reference_a = a_full.clone().requires_grad_()
    reference_w = w_full.clone().requires_grad_()
    reference = torch.tanh(reference_a @ reference_w).sum()
    reference.backward()
    out["loss (DTensor)"], out["loss (one process)"] = loss.item(), reference.item()
    # The gradient of the replicated weight comes back as a Partial DTensor:
    # each rank holds the contribution of its own rows, and the sum over ranks
    # is only taken when someone needs it (full_tensor() here, an optimizer's
    # redistribute in real code).
    out["a.grad placements"] = str(a.grad.placements)
    out["w.grad placements"] = str(w.grad.placements)
    out["max |grad w - reference|"] = float((w.grad.full_tensor() - reference_w.grad).abs().max())
    out["max |grad a - reference|"] = float((a.grad.full_tensor() - reference_a.grad).abs().max())

    plain = torch.ones(4)
    out["DTensor + torch.Tensor"] = _attempt(lambda: a.detach() + plain)
    with implicit_replication():
        # Inside this context a plain tensor counts as replicated on the mesh.
        out["... inside implicit_replication()"] = str((a.detach() + plain).placements)

    def local_rule(x: torch.Tensor) -> torch.Tensor:
        # Runs on the local shard as an ordinary tensor: anything goes, but the
        # result must really have the declared placement.
        return x * 10 + rank

    mapped = local_map(local_rule, out_placements=[Shard(0)], in_placements=([Shard(0)],))
    counting = distribute_tensor(torch.arange(8.0), mesh, [Shard(0)])
    out["local_map(x * 10 + rank) on arange(8)"] = mapped(counting).full_tensor().tolist()

    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        # Prints a table of which rank holds which block (rank 0 prints only).
        visualize_sharding(distribute_tensor(torch.zeros(6, 4), mesh, [Shard(1)]))
    out["visualize_sharding(Shard(1))"] = text.getvalue()

    factories: dict[str, Any] = {}
    shard = [Shard(0)]
    calls: dict[str, Callable[[], DTensor]] = {
        "zeros(4, 3)": lambda: dt.zeros(4, 3, device_mesh=mesh, placements=shard),
        "ones(4, 3)": lambda: dt.ones(4, 3, device_mesh=mesh, placements=shard),
        "full((4, 3), 7.0)": lambda: dt.full((4, 3), 7.0, device_mesh=mesh, placements=shard),
        "empty(4, 3)": lambda: dt.empty(4, 3, device_mesh=mesh, placements=shard),
        "linspace(0, 1, 4)": lambda: dt.linspace(0, 1, 4, device_mesh=mesh, placements=shard),
        "logspace(0, 3, 4)": lambda: dt.logspace(0, 3, 4, device_mesh=mesh, placements=shard),
        "rand(4, 3)": lambda: dt.rand(4, 3, device_mesh=mesh, placements=shard),
        "randn(4, 3)": lambda: dt.randn(4, 3, device_mesh=mesh, placements=shard),
    }
    for name, call in calls.items():
        # Factories create only the local shard: no full tensor ever exists.
        made = _attempt(call)
        if isinstance(made, DTensor):
            factories[name] = {
                "global shape": tuple(made.shape),
                "local shape": tuple(made.to_local().shape),
                "local values": "uninitialized" if "empty" in name else made.to_local().tolist(),
            }
        else:
            factories[name] = made
    out["factories"] = factories
    out["device_mesh"] = str(a.device_mesh)
    return out


def dtensor_ops(world_size: int = 2) -> dict[str, Any]:
    """A small computation with autograd on sharded inputs, compared with the
    same computation on ordinary tensors, plus the helpers around DTensor."""
    per_rank = launch(ops_worker, world_size, timeout=_TIMEOUT)
    out = per_rank[0]
    factories = out.pop("factories")
    rows = []
    for name, facts in factories.items():
        if isinstance(facts, dict):
            rows.append({"call": f"dt.{name}", "outcome": "ran", **facts})
        else:
            # DTensor's random ops keep the ranks' random streams in step with an
            # RNG tracker that needs a CUDA-like device; a CPU mesh has none.
            rows.append({"call": f"dt.{name}", "outcome": f"unavailable on a CPU mesh: {facts}"})
    out["factories (rank 0)"] = rows
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(dtensor_ops())
