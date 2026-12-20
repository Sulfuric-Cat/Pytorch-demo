"""FSDP2: when parameters are sharded, unshard, reshard, prefetch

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
from torch.distributed.fsdp import FSDPModule, fully_shard, register_fsdp_forward_method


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


def _attempt(fn: Callable[[], Any]) -> Any:
    """Run one part of a worker and keep its error text instead of failing the
    whole launch: which parts run on a CPU mesh is itself the lesson."""
    try:
        return fn()
    except (RuntimeError, AssertionError, ValueError, TypeError, NotImplementedError) as err:
        message = str(err).strip().splitlines()[0] if str(err).strip() else "(no message)"
        return f"{type(err).__name__}: {message[:160]}"


def _shard_layers(model: nn.Sequential, mesh: DeviceMesh, **options: Any) -> nn.Sequential:
    """fully_shard bottom-up: each Linear is its own communication group, the
    root collects what is left. Root-only sharding would gather everything at
    once and leave nothing to overlap."""
    for layer in model:
        if isinstance(layer, nn.Linear):
            fully_shard(layer, mesh=mesh, **options)
    fully_shard(model, mesh=mesh, **options)
    return model


def fsdp_lifecycle_worker(rank: int, world_size: int) -> dict[str, Any]:
    """Watch the parameters switch between sharded and unsharded."""
    mesh = init_device_mesh("cpu", (world_size,))
    model = _shard_layers(_mlp((4, 6, 6, 3)), mesh)
    x = _data(4, 4, seed=9)
    seen: list[dict[str, str]] = []

    def look(moment: str) -> None:
        # A sharded parameter is a DTensor; an unsharded one a plain Parameter.
        kinds = {
            name: f"{type(layer.weight).__name__} {tuple(layer.weight.shape)}"
            for name, layer in (("layer 0", model[0]), ("layer 2", model[2]), ("layer 4", model[4]))
        }
        seen.append({"moment": moment, **kinds})

    look("after fully_shard")
    # unshard() gathers only the module's own group, not its children's.
    model[2].unshard()
    look("after model[2].unshard()")
    # With async_op=True unshard returns an UnshardHandle at once; the
    # all_gather runs in the background until wait() is called.
    handle = model[0].unshard(async_op=True)
    handle.wait()
    look("after model[0].unshard(async_op=True).wait()")
    model[0].reshard()
    model[2].reshard()
    look("after reshard()")
    out = model(x)
    # reshard_after_forward defaults to True for inner modules and False for
    # the root, whose parameters (none here) backward needs first anyway.
    look("after forward")
    out.sum().backward()
    look("after backward")
    facts: dict[str, Any] = {
        "type(model)": type(model).__name__,
        "isinstance(model[0], FSDPModule)": isinstance(model[0], FSDPModule),
        "states": seen,
    }

    # Gradient accumulation: skip the reduce-scatter on all but the last
    # micro-step. FSDP keeps the unreduced gradient on its unsharded parameter
    # internally, so the sharded parameter's .grad stays empty until then.
    model.zero_grad()
    model.set_requires_gradient_sync(False)
    model(x[:2]).sum().backward()
    grad = model[0].weight.grad
    facts["model[0].weight.grad after a backward without sync"] = repr(grad)
    model.set_requires_gradient_sync(True)
    model(x[2:]).sum().backward()
    grad = model[0].weight.grad
    facts["... after the next synced backward"] = (
        f"{type(grad).__name__} local {tuple(grad.to_local().shape)}"
    )
    single = _mlp((4, 6, 6, 3))
    single(x).sum().backward()
    # Both micro-batches together, as if it had been one batch.
    facts["max |accumulated grad - one big batch|"] = float(
        (grad.full_tensor() - single[0].weight.grad).abs().max()
    )
    # Explicit prefetching: start gathering the next layer's parameters as soon
    # as the current layer begins, instead of when the next one is reached.
    model[0].set_modules_to_forward_prefetch([model[2]])
    model[2].set_modules_to_forward_prefetch([model[4]])
    model[4].set_modules_to_backward_prefetch([model[2]])
    model[2].set_modules_to_backward_prefetch([model[0]])
    # Keep every layer unsharded between forward and backward: no second
    # all_gather in backward, more memory in exchange.
    model.set_reshard_after_forward(False)
    model.set_reshard_after_backward(True)
    out = model(x)
    facts["after forward with reshard_after_forward=False"] = type(model[0].weight).__name__
    out.sum().backward()
    facts["... and after backward (reshard_after_backward=True)"] = type(model[0].weight).__name__
    facts["prefetching set, one more step ran"] = True

    class Predictor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer = _mlp((4, 3))[0]

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            return self.layer(h)

        def predict(self, h: torch.Tensor) -> torch.Tensor:
            return self.layer(h).argmax(dim=-1)

    predictor = fully_shard(Predictor(), mesh=mesh)
    # FSDP hooks only forward(); another method sees sharded parameters.
    facts["predict() before registering"] = _attempt(lambda: predictor.predict(x))
    register_fsdp_forward_method(predictor, "predict")
    facts["predict() after register_fsdp_forward_method"] = predictor.predict(x).tolist()
    return facts


def fsdp2_lifecycle(world_size: int = 2) -> dict[str, Any]:
    """Parameter types at each moment of an FSDP2 step, gradient accumulation
    without communication, prefetching, and hooking a method other than forward."""
    # All ranks go through the same states in lockstep, so rank 0 speaks for them.
    return launch(fsdp_lifecycle_worker, world_size, timeout=_TIMEOUT)[0]


if __name__ == "__main__":
    from pprint import pprint

    pprint(fsdp2_lifecycle())
