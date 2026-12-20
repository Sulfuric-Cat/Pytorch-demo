"""Pipeline schedules: run, check, and draw who does what when

From torch-tour core/46, Pipelining and distributed checkpoint. Runs on its own; needs torch.

Generated from src/torch_tour/core/t46_pipelining_dcp.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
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
from torch.distributed.pipelining import PipelineStage, PipelineStageInfo
from torch.distributed.pipelining.schedules import (
    PipelineScheduleMulti,
    Schedule1F1B,
    ScheduleDualPipeV,
    ScheduleGPipe,
    ScheduleInterleaved1F1B,
    ScheduleInterleavedZeroBubble,
    ScheduleLoopedBFS,
    ScheduleZBVZeroBubble,
    analyze_pipeline_activation_liveness,
    get_schedule_class,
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


# Schedules whose stage placement is V-shaped: rank r holds stage r and the
# mirror stage n - 1 - r, so rank 0 holds both the first and the last stage.
_V_SHAPED = ("ZBVZeroBubble", "DualPipeV")


def _schedule_table() -> dict[str, type]:
    """Name -> schedule class, in the order the notebook offers them.

    The first two run one stage per rank (PipelineScheduleSingle), the others
    several stages per rank (PipelineScheduleMulti).
    """
    return {
        "GPipe": ScheduleGPipe,
        "1F1B": Schedule1F1B,
        "Interleaved1F1B": ScheduleInterleaved1F1B,
        "LoopedBFS": ScheduleLoopedBFS,
        "InterleavedZeroBubble": ScheduleInterleavedZeroBubble,
        "ZBVZeroBubble": ScheduleZBVZeroBubble,
        "DualPipeV": ScheduleDualPipeV,
    }


SCHEDULES = _schedule_table()


def _blocks(count: int, width: int = 4) -> nn.Sequential:
    """`count` Linear+Tanh blocks with weights that depend only on their position."""
    generator = torch.Generator().manual_seed(0)
    model = nn.Sequential(
        *[nn.Sequential(nn.Linear(width, width), nn.Tanh()) for _ in range(count)]
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.6)
    return model


def _data(batch: int, width: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(batch, width, generator=generator)
    return x, torch.randn(batch, width, generator=generator)


class Tap(nn.Module):
    """Wraps a stage's module and records when its backward reaches it.

    The forward is recorded by the stage's forward context (which knows the
    microbatch); the backward by a hook on the output, which fires when the
    gradient for that output arrives.
    """

    def __init__(self, inner: nn.Module, stage: int, log: list, current: dict) -> None:
        super().__init__()
        self.inner, self.stage, self.log, self.current = inner, stage, log, current

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        out = self.inner(h)
        microbatch = self.current.get(self.stage)
        if microbatch is not None and out.requires_grad:
            out.register_hook(lambda grad, m=microbatch: self._backward(m))
        return out

    def _backward(self, microbatch: int) -> None:
        self.log.append(("B", self.stage, microbatch))


def _stage_ids(schedule: str, rank: int, world_size: int, per_rank: int) -> list[int]:
    if per_rank == 1:
        return [rank]
    if schedule in _V_SHAPED:
        return [rank, 2 * world_size - 1 - rank]
    # Looped placement: rank r holds stages r, r + world_size, ...
    return [rank + k * world_size for k in range(per_rank)]


# Compute actions of the schedule IR; the rest (send, receive, reduce) are
# communication and bookkeeping.
_KINDS = {
    "FORWARD": "F",
    "FULL_BACKWARD": "B",
    "BACKWARD_INPUT": "I",
    "BACKWARD_WEIGHT": "W",
}


def _compute_actions(schedule: Any, rank: int) -> list[tuple[str, int, int]]:
    """This rank's compute actions in the order the schedule executes them.

    Multi-stage schedules run from an explicit action list (`pipeline_order`,
    not documented, read here for the picture). Compound actions that overlap
    a forward and a backward are listed one after the other.
    """
    actions = []
    for action in schedule.pipeline_order[rank]:
        if action is None:
            continue
        for part in action.sub_actions or (action,):
            kind = _KINDS.get(part.computation_type.name)
            if kind is not None:
                actions.append((kind, part.stage_index, part.microbatch_index))
    return actions


def schedule_worker(
    rank: int, world_size: int, schedule: str, n_microbatches: int, batch: int
) -> dict[str, Any]:
    """Build this rank's stages, run one step of the schedule, compare with
    the unsplit model."""
    # get_schedule_class maps a name (as in a config file) to the class.
    cls = get_schedule_class(schedule)
    multi = issubclass(cls, PipelineScheduleMulti)
    per_rank = 2 if multi else 1
    n_stages = per_rank * world_size
    model, reference = _blocks(n_stages), _blocks(n_stages)
    x, y = _data(batch)
    loss_fn = nn.MSELoss()
    reference_loss = loss_fn(reference(x), y)
    reference_loss.backward()

    log: list[tuple[str, int, int]] = []
    current: dict[int, int | None] = {}

    @contextlib.contextmanager
    def record_forward(info: PipelineStageInfo) -> Iterator[None]:
        # One probe forward infers shapes before the real microbatches run.
        real = not info.is_metadata_inference
        current[info.stage_index] = info.microbatch_index if real else None
        if real:
            log.append(("F", info.stage_index, info.microbatch_index))
        yield

    ids = _stage_ids(schedule, rank, world_size, per_rank)
    stages = []
    for i in ids:
        # PipelineStage needs the module, its index, the total count and a device;
        # it learns the input shapes from the probe forward.
        stage = PipelineStage(Tap(model[i], i, log, current), i, n_stages, torch.device("cpu"))
        stage.register_forward_context(record_forward)
        stages.append(stage)
    # scale_grads=True (the default) divides the accumulated gradients by the
    # number of microbatches, so they equal the full-batch gradient of a mean loss.
    # A PipelineScheduleSingle drives one stage per rank, a
    # PipelineScheduleMulti several; both are run by calling step().
    runner = cls(stages if multi else stages[0], n_microbatches, loss_fn=loss_fn)
    losses: list[torch.Tensor] = []
    kwargs: dict[str, Any] = {}
    if n_stages - 1 in ids:
        kwargs = {"target": y, "losses": losses}
    # The whole batch goes in on the rank with stage 0; the schedule cuts it.
    output = runner.step(x, **kwargs) if 0 in ids else runner.step(**kwargs)

    mine = [p for i in ids for p in model[i].parameters()]
    theirs = [p for i in ids for p in reference[i].parameters()]
    out: dict[str, Any] = {
        "stages": ids,
        "max |grad - single process|": max(
            float((a.grad - b.grad).abs().max()) for a, b in zip(mine, theirs, strict=True)
        ),
        "actions": _compute_actions(runner, rank) if multi else log,
    }
    if losses:
        out["microbatch losses"] = [loss.item() for loss in losses]
        out["mean of microbatch losses"] = torch.stack(losses).mean().item()
        out["single-process loss"] = reference_loss.item()
        out["max |output - single process|"] = float((output - reference(x)).detach().abs().max())
    if multi:
        # A PipelineActivationLiveness plan: which activations must be kept
        # alive at the same time on this rank, and how few buffers ("slots")
        # suffice if they are reused.
        plan = analyze_pipeline_activation_liveness(
            runner, pp_rank=rank, stage_indices=ids, granularity="stage_microbatch"
        )
        out["activation slots needed"] = plan.num_slots
    return out


def timeline(
    actions: dict[int, list[tuple[str, int, int]]], n_stages: int
) -> dict[int, list[dict[str, Any] | None]]:
    """Place every rank's actions in time slots.

    Each rank runs its actions in the recorded order; an action starts after
    the rank's previous action and after the action it waits for on another
    rank: a forward needs the previous stage's forward of the same microbatch,
    a backward the next stage's backward. Real durations differ, but this
    ordering shows the bubbles that the schedule implies.
    """
    slot_of: dict[tuple[str, int, int], int] = {}
    position = dict.fromkeys(actions, 0)
    free = dict.fromkeys(actions, 0)

    def ready(kind: str, stage: int, microbatch: int) -> int | None:
        """Earliest slot allowed by cross-rank dependencies, or None if unknown yet."""
        if kind == "F":
            needed = [("F", stage - 1, microbatch)] if stage > 0 else []
        elif kind in ("B", "I"):
            later = stage + 1
            needed = (
                [("F", stage, microbatch)]
                if later == n_stages
                else [(k, later, microbatch) for k in ("B", "I")]
            )
        else:
            needed = [("I", stage, microbatch)]
        if not needed:
            return 0
        found = [slot_of[d] for d in needed if d in slot_of]
        return max(found) + 1 if found else None

    progress = True
    while progress:
        progress = False
        for rank, todo in actions.items():
            while position[rank] < len(todo):
                kind, stage, microbatch = todo[position[rank]]
                earliest = ready(kind, stage, microbatch)
                if earliest is None:
                    break
                slot = max(earliest, free[rank])
                slot_of[(kind, stage, microbatch)] = slot
                free[rank] = slot + 1
                position[rank] += 1
                progress = True
    result: dict[int, list[dict[str, Any] | None]] = {}
    for rank, todo in actions.items():
        row: list[dict[str, Any] | None] = [None] * free[rank]
        for kind, stage, microbatch in todo[: position[rank]]:
            row[slot_of[(kind, stage, microbatch)]] = {
                "kind": kind,
                "stage": stage,
                "microbatch": microbatch,
            }
        result[rank] = row
    return result


def pipeline_schedules(
    schedule: str = "1F1B", world_size: int = 2, n_microbatches: int = 4, microbatch_size: int = 2
) -> dict[str, Any]:
    """Split a stack of blocks over the ranks (two stages per rank for the
    interleaved and zero-bubble schedules), run one training step and compare
    the output, the loss and every gradient with the unsplit model."""
    if schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {list(SCHEDULES)}")
    # Equal microbatches: then the mean of the microbatch losses is exactly the
    # loss of the whole batch, and the gradients can be compared one to one.
    batch = microbatch_size * n_microbatches
    per_rank = launch(
        schedule_worker, world_size, (schedule, n_microbatches, batch), timeout=_TIMEOUT
    )
    n_stages = sum(len(r["stages"]) for r in per_rank)
    # Forwards and backwards come from different sources (recorded calls for
    # single-stage schedules, the action list for multi-stage ones); both are
    # the order in which the rank really ran them.
    slots = timeline({rank: r["actions"] for rank, r in enumerate(per_rank)}, n_stages)
    busy = sum(1 for row in slots.values() for a in row if a is not None)
    length = max(len(row) for row in slots.values())
    last = next(r for r in per_rank if "microbatch losses" in r)
    return {
        "schedule class": SCHEDULES[schedule].__name__,
        "stages per rank": {rank: r["stages"] for rank, r in enumerate(per_rank)},
        "timeline": slots,
        # Idle share of rank-slots: the bubble the schedule leaves.
        "bubble fraction": round(1 - busy / (length * world_size), 3),
        "microbatch losses": last["microbatch losses"],
        "mean of microbatch losses": last["mean of microbatch losses"],
        "single-process loss": last["single-process loss"],
        "max |output - single process|": last["max |output - single process|"],
        "max |grad - single process|": max(r["max |grad - single process|"] for r in per_rank),
        "activation slots needed per rank": [r.get("activation slots needed") for r in per_rank],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(pipeline_schedules())
