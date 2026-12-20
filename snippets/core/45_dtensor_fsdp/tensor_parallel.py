"""Tensor parallelism: parallelize_module plans

From torch-tour core/45, DeviceMesh, DTensor and FSDP2. Runs on its own; needs torch.

Generated from src/torch_tour/core/t45_dtensor_fsdp.py by tools/snippets.py. Edit that file, not this one.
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
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor.debug import CommDebugMode
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    PrepareModuleInput,
    PrepareModuleInputOutput,
    PrepareModuleOutput,
    RowwiseParallel,
    SequenceParallel,
    loss_parallel,
    parallelize_module,
)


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


def _comms(mode: CommDebugMode) -> dict[str, int]:
    """Collective name -> how often it ran, from a CommDebugMode."""
    return {op.__name__: count for op, count in mode.get_comm_counts().items()}


class Block(nn.Module):
    """LayerNorm then a two-layer MLP: the shape of a transformer feed-forward."""

    def __init__(self, width: int = 4, hidden: int = 8) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, hidden)
        self.down = nn.Linear(hidden, width)
        generator = torch.Generator().manual_seed(3)
        with torch.no_grad():
            # Overwrite every default initialization: those draw from the
            # global RNG, which need not be in the same state on every rank.
            for parameter in self.parameters():
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.5)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.down(torch.relu(self.up(self.norm(h))))


def _local(t: torch.Tensor) -> torch.Tensor:
    """A plain tensor from whatever a parallel module returned.

    With use_local_output=True the styles return the local tensor, sometimes
    still wrapped as an AsyncCollectiveTensor whose collective has not been
    waited for; arithmetic on it waits, so this is just a readable copy.
    """
    return t.full_tensor() if isinstance(t, DTensor) else t * 1


def tensor_parallel_worker(rank: int, world_size: int) -> dict[str, Any]:
    """Parallelize the same small models in several ways; compare each result
    with the unparallelized model on the full input."""
    mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("tp",))
    rows: list[dict[str, Any]] = []
    x = _data(4, 4, seed=7)

    def check(plan: str, got: torch.Tensor, expected: torch.Tensor, mode: CommDebugMode) -> None:
        rows.append(
            {
                "plan": plan,
                "max |output - single process|": float(
                    (_local(got) - expected).abs().max().detach()
                ),
                "collectives": _comms(mode) or "none",
            }
        )

    # 1. Megatron-style MLP: the first layer splits its output features
    # (columns of the math, rows of the weight), the second its input features.
    # The activation between them stays sharded, so the pair costs a single
    # all_reduce at the very end.
    reference = _mlp((4, 8, 4))
    model = parallelize_module(
        copy.deepcopy(reference), mesh, {"0": ColwiseParallel(), "2": RowwiseParallel()}
    )
    mode = CommDebugMode()
    with mode:
        y = model(x)
    check("0: ColwiseParallel, 2: RowwiseParallel", y, reference(x), mode)
    _local(y).sum().backward()
    reference(x).sum().backward()
    layers = [
        {
            "parameter": name,
            "global shape": tuple(param.shape),
            "local shape": tuple(param.to_local().shape),
            "placements": str(param.placements),
        }
        for name, param in model.named_parameters()
    ]
    grad = model[0].weight.grad.full_tensor()
    rows[-1]["max |grad - single process|"] = float((grad - reference[0].weight.grad).abs().max())

    # 2. Sequence parallelism: LayerNorm works per token, so each rank can
    # normalize its own slice of the sequence. The input arrives sharded on the
    # sequence dimension (Shard(1)) and the output leaves sharded the same way.
    block = Block()
    tokens = _data(2, 6, 4, seed=8)
    seq = parallelize_module(
        copy.deepcopy(block),
        mesh,
        {
            "norm": SequenceParallel(),
            "up": ColwiseParallel(input_layouts=Shard(1)),
            "down": RowwiseParallel(output_layouts=Shard(1)),
        },
    )
    mode = CommDebugMode()
    with mode:
        y = seq(tokens.chunk(world_size, dim=1)[rank])
    check(
        "norm: SequenceParallel, up: Colwise(Shard(1) in), down: Rowwise(Shard(1) out)",
        y,
        block(tokens).chunk(world_size, dim=1)[rank],
        mode,
    )

    # 3. PrepareModuleInput: the batch arrives split over ranks, but a
    # column-parallel layer needs the whole input on every rank.
    prepared = parallelize_module(
        copy.deepcopy(reference),
        mesh,
        {
            "": PrepareModuleInput(input_layouts=Shard(0), desired_input_layouts=Replicate()),
            "0": ColwiseParallel(),
            "2": RowwiseParallel(),
        },
    )
    mode = CommDebugMode()
    with mode:
        y = prepared(x.chunk(world_size)[rank])
    check(
        "'': PrepareModuleInput(Shard(0) -> Replicate()), 0/2: Colwise/Rowwise",
        y,
        reference(x),
        mode,
    )

    # 4. PrepareModuleOutput: hand the result on split by batch again.
    finished = parallelize_module(
        copy.deepcopy(reference),
        mesh,
        {
            "0": ColwiseParallel(),
            "2": RowwiseParallel(use_local_output=False),
            "": PrepareModuleOutput(output_layouts=Replicate(), desired_output_layouts=Shard(0)),
        },
    )
    mode = CommDebugMode()
    with mode:
        y = finished(x)
    check(
        "'': PrepareModuleOutput(Replicate() -> Shard(0))",
        y,
        reference(x).chunk(world_size)[rank],
        mode,
    )

    # 5. PrepareModuleInputOutput on an unparallelized layer: gather the batch
    # in, compute redundantly, split it out. Only the conversions are parallel.
    plain = _mlp((4, 4))[0]
    wrapped = parallelize_module(
        copy.deepcopy(plain),
        mesh,
        PrepareModuleInputOutput(
            input_layouts=Shard(0),
            desired_input_layouts=Replicate(),
            use_local_input=True,
            output_layouts=Replicate(),
            desired_output_layouts=Shard(0),
        ),
    )
    mode = CommDebugMode()
    with mode:
        y = wrapped(x.chunk(world_size)[rank])
    check(
        "PrepareModuleInputOutput(gather in, split out)", y, plain(x).chunk(world_size)[rank], mode
    )

    # 6. loss_parallel: the logits stay sharded over the class dimension and
    # cross_entropy is computed without ever gathering them.
    head = _mlp((4, 6))[0]
    sharded_head = parallelize_module(
        copy.deepcopy(head), mesh, ColwiseParallel(use_local_output=False)
    )
    target = torch.tensor([0, 5, 2, 3])
    logits = sharded_head(x)
    mode = CommDebugMode()
    with mode, loss_parallel():
        loss = nn.functional.cross_entropy(logits, target)
        loss.backward()
    expected = nn.functional.cross_entropy(head(x), target)
    rows.append(
        {
            "plan": "head: ColwiseParallel(use_local_output=False) + loss_parallel()",
            "logits placements": str(logits.placements),
            "max |output - single process|": abs(loss.full_tensor().item() - expected.item()),
            "collectives": _comms(mode),
        }
    )
    return {"checks": rows, "parameters": layers}


def tensor_parallel(world_size: int = 2) -> dict[str, Any]:
    """Each plan maps module names to a parallel style; every output is
    compared with the unparallelized model on the same input."""
    per_rank = launch(tensor_parallel_worker, world_size, timeout=_TIMEOUT)
    checks = per_rank[0]["checks"]
    for i, row in enumerate(checks):
        # Every rank checks its own piece; report the worst rank.
        row["max |output - single process|"] = max(
            r["checks"][i]["max |output - single process|"] for r in per_rank
        )
    return {
        "checks": checks,
        "parameters (rank 0)": per_rank[0]["parameters"],
        "parameters (last rank)": per_rank[-1]["parameters"],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(tensor_parallel())
