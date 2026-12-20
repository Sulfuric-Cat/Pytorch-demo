"""Communication hooks: what is sent and how exact the result is

From torch-tour core/44, DistributedDataParallel. Runs on its own; needs torch.

Generated from src/torch_tour/core/t44_ddp.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import copy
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
from torch.distributed.algorithms.ddp_comm_hooks import debugging_hooks, default_hooks
from torch.distributed.algorithms.ddp_comm_hooks import powerSGD_hook as powersgd
from torch.nn.parallel import DistributedDataParallel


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


def _mlp(seed: int, sizes: tuple[int, ...] = (2, 16, 3)) -> nn.Sequential:
    """A small MLP whose weights depend only on `seed`.

    Drawing the weights from a private generator gives every process the same
    model without touching the global RNG of whoever calls this.
    """
    layers: list[nn.Module] = []
    for i, (fan_in, fan_out) in enumerate(itertools.pairwise(sizes)):
        layers += [nn.Linear(fan_in, fan_out)] + ([nn.Tanh()] if i < len(sizes) - 2 else [])
    model = nn.Sequential(*layers)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.4)
    return model


def _flat(module: nn.Module, grads: bool = False) -> torch.Tensor:
    """All parameters (or their gradients) as one vector, for comparisons."""
    values = [p.grad if grads else p.detach() for p in module.parameters()]
    return torch.cat([v.flatten() for v in values]).clone()


def _batch(
    rank: int, step: int, features: int = 2, size: int = 8
) -> tuple[torch.Tensor, torch.Tensor]:
    """A deterministic regression batch that differs per rank and step."""
    generator = torch.Generator().manual_seed(1000 * step + rank)
    x = torch.randn(size, features, generator=generator)
    return x, x.sum(dim=1, keepdim=True).sin()


def comm_hooks_worker(rank: int, world_size: int, approximation_rank: int) -> dict[str, Any]:
    """The gradient each hook delivers, for the same model and data."""
    base = _mlp(seed=0, sizes=(4, 32, 32, 1))
    x, y = _batch(rank, 0, features=4, size=16)
    alone = copy.deepcopy(base)
    nn.functional.mse_loss(alone(x), y).backward()
    out: dict[str, Any] = {"local": _flat(alone, grads=True)}
    seen: list[dict[str, Any]] = []

    def counting_hook(state, bucket):
        # A hook receives each gradient bucket (a flat tensor holding several
        # parameters' gradients) and returns a Future of the reduced tensor.
        # No type hints here on purpose: DDP compares the hook's annotations with
        # the GradBucket class itself, and this module's postponed annotations
        # (`from __future__ import annotations`) are strings, which it rejects.
        seen.append(
            {
                "bucket": bucket.index(),
                "elements": bucket.buffer().numel(),
                "dtype": str(bucket.buffer().dtype),
                "tensors in bucket": len(bucket.gradients()),
                "last bucket": bucket.is_last(),
            }
        )
        return default_hooks.allreduce_hook(state, bucket)

    def power_state() -> powersgd.PowerSGDState:
        # PowerSGD sends two low-rank factors instead of the gradient matrix.
        # start_powerSGD_iter=2: plain all_reduce first (the docs advise a
        # warm-up of about 10% of training); min_compression_rate=1 so that
        # even this small model's matrices are compressed.
        return powersgd.PowerSGDState(
            process_group=None,
            matrix_approximation_rank=approximation_rank,
            start_powerSGD_iter=2,
            min_compression_rate=1,
        )

    hooks = default_hooks
    # name -> (hook, whether it needs a PowerSGDState)
    registrations: dict[str, tuple[Any, bool]] = {
        "no hook (built-in all_reduce)": (None, False),
        "allreduce_hook": (hooks.allreduce_hook, False),
        "custom hook wrapping allreduce_hook": (counting_hook, False),
        "fp16_compress_hook": (hooks.fp16_compress_hook, False),
        "bf16_compress_hook": (hooks.bf16_compress_hook, False),
        "powerSGD_hook": (powersgd.powerSGD_hook, True),
        "fp16_compress_wrapper(powerSGD_hook)": (
            hooks.fp16_compress_wrapper(powersgd.powerSGD_hook),
            True,
        ),
        "bf16_compress_wrapper(powerSGD_hook)": (
            hooks.bf16_compress_wrapper(powersgd.powerSGD_hook),
            True,
        ),
        "batched_powerSGD_hook": (powersgd.batched_powerSGD_hook, True),
        "noop_hook": (debugging_hooks.noop_hook, False),
    }
    for name, (hook, needs_state) in registrations.items():
        try:
            # A hook can be registered only once per DDP instance, hence a fresh one.
            model = DistributedDataParallel(copy.deepcopy(base))
            state = power_state() if needs_state else None
            if hook is not None:
                model.register_comm_hook(state, hook)
            for _ in range(3):
                # Three backward passes: PowerSGD compresses from the third on.
                model.zero_grad()
                nn.functional.mse_loss(model(x), y).backward()
            result: dict[str, Any] = {"gradient": _flat(model.module, grads=True)}
            if state is not None:
                # (rate, elements before compression, elements after)
                result["compression"] = state.compression_stats()
            out[name] = result
        except (TypeError, RuntimeError, AssertionError) as err:
            message = str(err).strip() or "raised without a message inside the hook"
            out[name] = f"{type(err).__name__}: {message[:150]}"
    out["buckets"] = seen[:1]
    return out


def comm_hooks(world_size: int = 2, approximation_rank: int = 1) -> dict[str, Any]:
    """Register each built-in hook and compare the gradient it produces with the
    exact mean of the local gradients, next to the payload it sends."""
    per_rank = launch(comm_hooks_worker, world_size, (approximation_rank,), timeout=_TIMEOUT)
    exact = torch.stack([result["local"] for result in per_rank]).mean(dim=0)
    elements = exact.numel()
    rows = []
    for name, result in per_rank[0].items():
        if name in ("local", "buckets"):
            continue
        if isinstance(result, str):
            rows.append({"hook": name, "outcome": result})
            continue
        gradients = [r[name]["gradient"] for r in per_rank]
        # Payload per backward pass, computed from the bucket size and what the
        # hook transmits; it is not measured on the wire.
        if name == "noop_hook":
            sent = 0.0
        elif "compression" in result and result["compression"][2]:
            sent = elements * 4 / result["compression"][0]
        else:
            sent = elements * 4.0
        if "fp16" in name:
            sent /= 2
        rows.append(
            {
                "hook": name,
                "outcome": "ran",
                "payload bytes per backward": round(sent),
                "relative error vs exact mean": float((gradients[0] - exact).norm() / exact.norm()),
                "ranks agree": all(torch.equal(g, gradients[0]) for g in gradients),
            }
        )
    return {
        "gradient elements": elements,
        "first bucket seen by the custom hook": per_rank[0]["buckets"],
        "hooks": rows,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(comm_hooks())
