"""DP-SGD on two processes

From torch-tour opacus/05, Fast gradient clipping and distributed DP. Runs on its own; needs opacus, torch.

Generated from src/torch_tour/ecosystem/opacus/t05_fast_clipping.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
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

import opacus.optimizers as optimizers
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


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


def report(value: Any) -> None:
    """Send an intermediate record (for example one training step) to the parent.

    Outside a worker this does nothing, so the same function can also be run
    in-process as a single-process baseline.
    """
    if _pipe is not None:
        _pipe.send_bytes(pickle.dumps(("record", _rank, value)))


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


def _generator(seed: int) -> torch.Generator:
    # A private Generator keeps the global RNG untouched, so calling a data
    # helper never changes the random numbers of the demo that called it.
    return torch.Generator().manual_seed(seed)


def moons(n: int = 400, noise: float = 0.15, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Two interleaving half circles: the classic non-linear 2-class problem."""
    g = _generator(seed)
    half = n // 2
    t = torch.rand(half, generator=g) * math.pi
    upper = torch.stack([torch.cos(t), torch.sin(t)], dim=1)
    lower = torch.stack([1 - torch.cos(t), 0.5 - torch.sin(t)], dim=1)
    x = torch.cat([upper, lower]) + noise * torch.randn(2 * half, 2, generator=g)
    y = torch.cat([torch.zeros(half), torch.ones(half)]).long()
    return x, y


DELTA = 1e-5


def moon_splits(n_train: int = 1000, seed: int = 0) -> dict[str, torch.Tensor]:
    """Two half moons with noise: train and validation sets."""
    x, y = moons(n_train, noise=0.15, seed=seed)
    x_val, y_val = moons(500, noise=0.15, seed=seed + 1000)
    return {"x": x, "y": y, "x_val": x_val, "y_val": y_val}


def mlp(seed: int = 0, hidden: int = 32) -> nn.Sequential:
    """2 -> hidden -> hidden -> 2 with tanh.

    Tanh instead of ReLU is a common choice for DP-SGD: clipped, noisy
    updates push ReLU units into the dead zone more easily.
    """
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(2, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 2)
    )


def dp_ddp_worker(
    rank: int, world_size: int, clipping: str, steps: int, seed: int
) -> dict[str, Any]:
    """One rank of private data-parallel training."""
    import warnings

    from opacus import PrivacyEngine
    from opacus.distributed import DifferentiallyPrivateDistributedDataParallel as DPDDP

    warnings.simplefilter("ignore", UserWarning)
    d = moon_splits(seed=seed)
    # Different initial weights per rank, to show that DPDDP's constructor
    # broadcasts rank 0's parameters to everyone.
    model = mlp(seed + rank)
    before = float(sum(p.sum() for p in model.parameters()))
    model = DPDDP(model)
    synced = float(sum(p.sum() for p in model.parameters()))
    engine = PrivacyEngine(accountant="rdp")
    n_params = len(list(model.parameters()))
    kwargs: dict[str, Any] = {}
    if clipping == "per_layer":
        kwargs = {"clipping": "per_layer", "max_grad_norm": [1.0 / n_params**0.5] * n_params}
    elif clipping == "ghost":
        kwargs = {"grad_sample_mode": "ghost", "criterion": nn.CrossEntropyLoss()}
    result = engine.make_private(
        module=model,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.5),
        # The full dataset on every rank: the distributed Poisson sampler
        # gives each rank its own share of each batch.
        data_loader=DataLoader(TensorDataset(d["x"], d["y"]), batch_size=50),
        noise_multiplier=1.0,
        **({"max_grad_norm": 1.0} | kwargs),
        noise_generator=torch.Generator().manual_seed(seed + rank),
    )
    if clipping == "ghost":
        model, optimizer, criterion, train_loader = result
    else:
        model, optimizer, train_loader = result
        criterion = nn.CrossEntropyLoss()
    sizes = []
    for i, (xb, yb) in enumerate(train_loader):
        if i == steps:
            break
        optimizer.zero_grad()
        criterion(model(xb), yb).backward()
        optimizer.step()
        sizes.append(len(xb))
        report({"rank": rank, "step": i + 1, "local batch": len(xb)})
    return {
        "rank": rank,
        "sum of weights before DPDDP": before,
        "sum of weights after DPDDP": synced,
        "sum of weights after training": float(sum(p.sum() for p in model.parameters())),
        "optimizer": type(optimizer).__name__,
        "sampler": type(train_loader.batch_sampler).__name__,
        "local batch sizes": sizes,
        "epsilon": float(engine.get_epsilon(DELTA)),
    }


def distributed_dp(
    clipping: str = "flat", steps: int = 10, world_size: int = 2, seed: int = 0
) -> dict[str, Any]:
    """Two CPU processes train one private model with gloo.

    Each rank samples its own Poisson batch, computes and clips its
    per-sample gradients locally, and the optimizer all-reduces the clipped
    sums. Noise is added on rank 0 only (DistributedDPOptimizer.add_noise),
    so the averaged update carries one noise draw, like single-process
    DP-SGD. The replicas stay identical: compare the weight sums.
    """
    # The worker is a top-level function: spawned processes import it by name.
    results = launch(dp_ddp_worker, world_size, (clipping, steps, seed))
    first = results[0]
    return {
        "rows": [{k: v for k, v in r.items() if k != "local batch sizes"} for r in results],
        "local batch sizes": {r["rank"]: r["local batch sizes"] for r in results},
        "replicas identical after training": all(
            abs(r["sum of weights after training"] - first["sum of weights after training"]) < 1e-5
            for r in results
        ),
        "distributed fast-clipping optimizer extends the single-process one": issubclass(
            optimizers.DistributedDPOptimizerFastGradientClipping,
            optimizers.DPOptimizerFastGradientClipping,
        ),
        "optimizer class for this setting": optimizers.get_optimizer_class(
            clipping="per_layer" if clipping == "per_layer" else "flat",
            distributed=True,
            grad_sample_mode="ghost" if clipping == "ghost" else "hooks",
        ).__name__,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(distributed_dp())
