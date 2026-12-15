"""core/46 · Pipelining and distributed checkpoint.

Pipeline parallelism cuts a model into consecutive stages on different ranks
and keeps them all busy by feeding microbatches through; the schedule decides
the order of forwards and backwards and how much idle time ("bubble") remains.
Distributed checkpointing saves a state dict whose tensors are spread over
many ranks, each rank writing its own pieces, and loads it again into any
other layout or number of ranks. Both run here on CPU processes over gloo.

Docs: https://docs.pytorch.org/docs/2.15/distributed.pipelining.html
      https://docs.pytorch.org/docs/2.15/distributed.checkpoint.html
"""

from __future__ import annotations

import contextlib
import copy
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save, torch_save_to_dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.pipelining import (
    PipelineStage,
    PipelineStageInfo,
    SplitPoint,
    build_stage,
    pipe_split,
    pipeline,
)
from torch.distributed.pipelining.microbatch import (
    TensorChunkSpec,
    merge_chunks,
    split_args_kwargs_into_chunks,
)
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
from torch.distributed.tensor import Replicate, Shard, distribute_tensor

from torch_tour import parallel
from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

_PP = "torch.distributed.pipelining"
_DCP = "torch.distributed.checkpoint"


def _alpha(name: str) -> Api:
    return Api(name, stability="alpha")


TOPIC = Topic(
    id="core/46",
    title="Pipelining and distributed checkpoint",
    summary=(
        "Split a model into pipeline stages by hand or with the tracer, run GPipe, 1F1B and "
        "the interleaved and zero-bubble schedules on CPU processes, draw what each rank does "
        "when, and save and load sharded state dicts with torch.distributed.checkpoint, "
        "including loading into a different number of ranks."
    ),
    apis=(
        _alpha(f"{_PP}.stage.PipelineStage"),
        _alpha(f"{_PP}.PipelineStage.register_forward_context"),
        _alpha(f"{_PP}.PipelineStageInfo"),
        _alpha(f"{_PP}.pipeline"),
        _alpha(f"{_PP}.Pipe"),
        _alpha(f"{_PP}.SplitPoint"),
        _alpha(f"{_PP}.pipe_split"),
        _alpha(f"{_PP}.stage.build_stage"),
        _alpha(f"{_PP}.microbatch.TensorChunkSpec"),
        _alpha(f"{_PP}.microbatch.split_args_kwargs_into_chunks"),
        _alpha(f"{_PP}.microbatch.merge_chunks"),
        _alpha(f"{_PP}.schedules.ScheduleGPipe"),
        _alpha(f"{_PP}.schedules.Schedule1F1B"),
        _alpha(f"{_PP}.schedules.ScheduleInterleaved1F1B"),
        _alpha(f"{_PP}.schedules.ScheduleLoopedBFS"),
        _alpha(f"{_PP}.schedules.ScheduleInterleavedZeroBubble"),
        _alpha(f"{_PP}.schedules.ScheduleZBVZeroBubble"),
        _alpha(f"{_PP}.schedules.ScheduleDualPipeV"),
        _alpha(f"{_PP}.schedules.PipelineScheduleSingle"),
        _alpha(f"{_PP}.schedules.PipelineScheduleSingle.step"),
        _alpha(f"{_PP}.schedules.PipelineScheduleMulti"),
        _alpha(f"{_PP}.schedules.PipelineScheduleMulti.step"),
        _alpha(f"{_PP}.schedules.get_schedule_class"),
        _alpha(f"{_PP}.schedules.analyze_pipeline_activation_liveness"),
        _alpha(f"{_PP}.schedules.PipelineActivationLiveness"),
        Api(f"{_DCP}.state_dict_saver.save"),
        Api(f"{_DCP}.state_dict_saver.async_save"),
        Api(f"{_DCP}.state_dict_loader.load"),
        Api(f"{_DCP}.FileSystemWriter"),
        Api(f"{_DCP}.FileSystemReader"),
        Api(f"{_DCP}.FileSystemReader.read_metadata"),
        Api(f"{_DCP}.DefaultSavePlanner"),
        Api(f"{_DCP}.DefaultLoadPlanner"),
        Api(f"{_DCP}.SavePlanner.create_local_plan"),
        Api(f"{_DCP}.SavePlanner.create_global_plan"),
        Api(f"{_DCP}.LoadPlanner.create_local_plan"),
        Api(f"{_DCP}.SavePlan"),
        Api(f"{_DCP}.LoadPlan"),
        Api(f"{_DCP}.planner.WriteItem"),
        Api(f"{_DCP}.ReadItem"),
        Api(f"{_DCP}.metadata.TensorStorageMetadata"),
        Api(f"{_DCP}.stateful.Stateful"),
        Api(f"{_DCP}.state_dict.get_state_dict"),
        Api(f"{_DCP}.state_dict.set_state_dict"),
        Api(f"{_DCP}.format_utils.dcp_to_torch_save"),
        Api(f"{_DCP}.format_utils.torch_save_to_dcp"),
        Api(f"{_DCP}.FsspecWriter"),
        Api(f"{_DCP}.FsspecReader"),
    ),
    docs=(
        "https://docs.pytorch.org/tutorials/intermediate/pipelining_tutorial.html",
        "https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html",
        "https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html",
    ),
)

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


# ---------------------------------------------------------------------------
# Microbatches
# ---------------------------------------------------------------------------


@demo("Microbatches: how a schedule splits and merges a batch")
def microbatches(batch: int = 8, chunks: int = 4) -> dict[str, Any]:
    """The helpers every schedule uses on its inputs and outputs, run locally."""
    x = torch.arange(float(batch * 2)).reshape(batch, 2)
    mask = torch.arange(batch) % 2 == 0
    # Positional args and kwargs are split along dim 0 unless a TensorChunkSpec
    # says otherwise; a non-tensor value would be copied to every chunk.
    args_chunks, kwargs_chunks = split_args_kwargs_into_chunks(
        (x,), {"mask": mask}, chunks, args_chunk_spec=(TensorChunkSpec(0),)
    )
    outputs = [a[0] * 10 for a in args_chunks]
    merged = merge_chunks(outputs, TensorChunkSpec(0))
    return {
        "x": x,
        "microbatch shapes": [tuple(a[0].shape) for a in args_chunks],
        "mask of microbatch 0": kwargs_chunks[0]["mask"].tolist(),
        # Sizes differ by at most one: 10 rows in 4 chunks gives 3, 3, 2, 2
        # (like torch.tensor_split, unlike torch.chunk's 3, 3, 3, 1).
        "merge_chunks(x * 10) == x * 10": torch.equal(merged, x * 10),
    }


# ---------------------------------------------------------------------------
# Schedules
# ---------------------------------------------------------------------------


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


@demo("Pipeline schedules: run, check, and draw who does what when", slow=True)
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
    per_rank = parallel.launch(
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


# ---------------------------------------------------------------------------
# Tracer frontend
# ---------------------------------------------------------------------------


class Marked(nn.Module):
    """A model that marks its own split point with pipe_split()."""

    def __init__(self) -> None:
        super().__init__()
        self.a, self.b, self.c = nn.Linear(4, 4), nn.Linear(4, 4), nn.Linear(4, 4)
        generator = torch.Generator().manual_seed(2)
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.6)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.a(h))
        # Everything above runs on stage 0, everything below on stage 1. The
        # call is a no-op when the model runs normally.
        pipe_split()
        return self.c(torch.relu(self.b(h)))


def tracer_worker(rank: int, world_size: int, n_microbatches: int) -> dict[str, Any]:
    """Split two models automatically and run each pipeline once."""
    x, _ = _data(8)
    out: dict[str, Any] = {}
    # Every rank traces the same model with the same example microbatch, so
    # all ranks agree on the split without any communication.
    marked = Marked()
    # pipeline() returns a Pipe: the traced model cut into submodules, plus
    # what is needed to build a runtime stage from each of them.
    pipe = pipeline(marked, mb_args=(x.chunk(n_microbatches)[0],))
    out["pipe_split: stages"] = pipe.num_stages
    out["pipe_split: graph"] = str(pipe.split_gm.code).strip()
    out["pipe_split: my parameters"] = [
        n for n, _ in pipe.get_stage_module(rank).named_parameters()
    ]
    result = ScheduleGPipe(pipe.build_stage(rank, torch.device("cpu")), n_microbatches).step(
        *((x,) if rank == 0 else ())
    )
    if rank == world_size - 1:
        out["pipe_split: max |output - unsplit|"] = float(
            (result - Marked()(x)).detach().abs().max()
        )

    # A split_spec instead of markers: split before submodule "2".
    sequential = _blocks(4)
    pipe = pipeline(
        sequential, mb_args=(x.chunk(n_microbatches)[0],), split_spec={"2": SplitPoint.BEGINNING}
    )
    stage_module = pipe.get_stage_module(rank)
    out["SplitPoint: my parameters"] = [n for n, _ in stage_module.named_parameters()]
    # build_stage separates splitting from stage creation, so the stage module
    # can be wrapped first (for example in FSDP or DDP) and then built.
    stage = build_stage(stage_module, rank, pipe.info(), torch.device("cpu"))
    result = ScheduleGPipe(stage, n_microbatches).step(*((x,) if rank == 0 else ()))
    if rank == world_size - 1:
        out["SplitPoint: max |output - unsplit|"] = float(
            (result - _blocks(4)(x)).detach().abs().max()
        )
    return out


@demo("Tracer frontend: pipeline(), pipe_split, SplitPoint, build_stage", slow=True)
def tracer_frontend(n_microbatches: int = 4) -> dict[str, Any]:
    """Let `pipeline()` cut an unchanged model into two stages, once at a
    `pipe_split()` marker and once at a `SplitPoint`, then run GPipe on them."""
    # Two stages, so two ranks; the tracer uses torch.export under the hood.
    per_rank = parallel.launch(tracer_worker, 2, (n_microbatches,), timeout=_TIMEOUT)
    merged = dict(per_rank[1])
    merged.update({k: v for k, v in per_rank[0].items() if "parameters" not in k})
    merged["pipe_split: rank 0 parameters"] = per_rank[0]["pipe_split: my parameters"]
    merged["pipe_split: rank 1 parameters"] = merged.pop("pipe_split: my parameters")
    merged["SplitPoint: rank 0 parameters"] = per_rank[0]["SplitPoint: my parameters"]
    merged["SplitPoint: rank 1 parameters"] = merged.pop("SplitPoint: my parameters")
    return merged


# ---------------------------------------------------------------------------
# Distributed checkpoint
# ---------------------------------------------------------------------------


class RecordingSavePlanner(dcp.DefaultSavePlanner):
    """The default planner, plus a record of the plans it makes."""

    def __init__(self) -> None:
        super().__init__()
        self.local: list[dict[str, Any]] = []
        self.global_items: list[list[str]] = []

    def create_local_plan(self) -> dcp.SavePlan:
        # Step 1 on every rank: one WriteItem per tensor piece or object it holds.
        plan = super().create_local_plan()
        self.local = [_write_item(item) for item in plan.items]
        return plan

    def create_global_plan(self, all_plans: list[dcp.SavePlan]):
        # Step 2 on the coordinator only: look at all ranks' plans together and
        # drop duplicates, so a replicated value is written once.
        plans, metadata = super().create_global_plan(all_plans)
        self.global_items = [[item.index.fqn for item in plan.items] for plan in plans]
        return plans, metadata


def _write_item(item: Any) -> dict[str, Any]:
    chunk = item.tensor_data.chunk if item.tensor_data is not None else None
    return {
        "key": item.index.fqn,
        "type": item.type.name,
        "offsets": tuple(chunk.offsets) if chunk is not None else "",
        "sizes": tuple(chunk.sizes) if chunk is not None else "",
    }


class RecordingLoadPlanner(dcp.DefaultLoadPlanner):
    """The default load planner, plus a record of what this rank reads."""

    def __init__(self) -> None:
        super().__init__()
        self.reads: list[dict[str, Any]] = []

    def create_local_plan(self) -> dcp.LoadPlan:
        plan = super().create_local_plan()
        # A ReadItem copies a box from a stored chunk into this rank's tensor.
        self.reads = [
            {
                "key": item.dest_index.fqn,
                "stored chunk starts at": tuple(item.storage_index.offset or ()),
                "read from (in chunk)": tuple(item.storage_offsets),
                "into (in my shard)": tuple(item.dest_offsets),
                "size": tuple(item.lengths),
            }
            for item in plan.items
        ]
        return plan


def _matrix(rows: int = 6, cols: int = 4) -> torch.Tensor:
    return torch.arange(float(rows * cols)).reshape(rows, cols)


def dcp_save_worker(rank: int, world_size: int, folder: str) -> dict[str, Any]:
    """Save a state dict with sharded, replicated and per-rank values; then
    load it back into a different sharding."""
    mesh = init_device_mesh("cpu", (world_size,))
    state = {
        "weight": distribute_tensor(_matrix(), mesh, [Shard(0)]),
        "bias": distribute_tensor(torch.arange(4.0), mesh, [Replicate()]),
        # A plain tensor with the same key on every rank counts as replicated:
        # DCP writes one copy. Values that differ per rank would be lost.
        "rank_value": torch.tensor([float(rank)]),
        "step": 7,
        "config": {"lr": 0.1},
    }
    planner = RecordingSavePlanner()
    # Collective: every rank must call save with the same keys.
    dcp.save(state, checkpoint_id=folder, planner=planner)
    out: dict[str, Any] = {"local plan": planner.local}
    if rank == 0:
        out["global plan (keys each rank writes)"] = planner.global_items
    # Load into Shard(1) on the same ranks: resharding happens while reading.
    target = {
        "weight": distribute_tensor(torch.zeros(6, 4), mesh, [Shard(1)]),
        "step": 0,
        "config": {"lr": 0.0},
    }
    reader = RecordingLoadPlanner()
    dcp.load(target, storage_reader=dcp.FileSystemReader(folder), planner=reader)
    out["loaded as Shard(1)"] = target["weight"].to_local()
    out["loaded step, config"] = (target["step"], target["config"])
    return out


def dcp_load_worker(rank: int, world_size: int, folder: str) -> dict[str, Any]:
    """Load a checkpoint written by a different number of ranks."""
    mesh = init_device_mesh("cpu", (world_size,))
    target = {"weight": distribute_tensor(torch.zeros(6, 4), mesh, [Shard(0)])}
    planner = RecordingLoadPlanner()
    dcp.load(target, checkpoint_id=folder, planner=planner)
    return {"my rows": target["weight"].to_local(), "reads": planner.reads}


@demo("Distributed checkpoint: who writes what, and loading with other ranks", slow=True)
def dcp_save_load(world_size: int = 2) -> dict[str, Any]:
    """Save from `world_size` ranks, list the files, then load the same
    checkpoint with a different sharding, with world_size + 1 ranks, and in
    this single process without any process group."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = str(Path(tmp) / "checkpoint")
        saved = parallel.launch(dcp_save_worker, world_size, (folder,), timeout=_TIMEOUT)
        files = [
            {"file": p.name, "bytes": p.stat().st_size} for p in sorted(Path(folder).iterdir())
        ]
        # The .metadata file maps every key to the chunks that hold it (a
        # TensorStorageMetadata per tensor), so a reader can find any piece
        # without knowing who wrote it.
        metadata = dcp.FileSystemReader(folder).read_metadata()
        chunks = [
            {
                "key": key,
                "kind": type(entry).__name__,
                "chunks (offsets, sizes)": [
                    (tuple(c.offsets), tuple(c.sizes)) for c in getattr(entry, "chunks", [])
                ],
            }
            for key, entry in metadata.state_dict_metadata.items()
        ]
        loaded = parallel.launch(dcp_load_worker, world_size + 1, (folder,), timeout=_TIMEOUT)
        # No process group in this process: load (and save) then work on one
        # rank. no_dist=True says so; without it DCP warns and assumes the same.
        single = {"weight": torch.zeros(6, 4), "rank_value": torch.zeros(1), "step": 0}
        dcp.load(single, checkpoint_id=folder, no_dist=True)
        # Conversion to a plain torch.save file for tools that know only that.
        dcp_to_torch_save(folder, Path(tmp) / "plain.pt")
        plain = torch.load(Path(tmp) / "plain.pt", weights_only=True)
        torch_save_to_dcp(Path(tmp) / "plain.pt", Path(tmp) / "back")
        back_files = sorted(p.name for p in (Path(tmp) / "back").iterdir())
    return {
        "files": files,
        "metadata": chunks,
        "local plans": [
            {"rank": r, **item} for r, s in enumerate(saved) for item in s["local plan"]
        ],
        "global plan (keys each rank writes)": saved[0]["global plan (keys each rank writes)"],
        "loaded as Shard(1), per rank": [s["loaded as Shard(1)"] for s in saved],
        "loaded step, config": saved[0]["loaded step, config"],
        f"rows per rank when loaded by {world_size + 1} ranks": [r["my rows"] for r in loaded],
        f"read items of the {world_size + 1} ranks": [
            {"rank": r, **item} for r, result in enumerate(loaded) for item in result["reads"]
        ],
        "single process: weight equals the saved matrix": torch.equal(single["weight"], _matrix()),
        "single process: rank_value (only one rank's copy was saved)": single["rank_value"].item(),
        "dcp_to_torch_save keys": sorted(plain),
        "torch_save_to_dcp files": back_files,
    }


class TrainState(Stateful):
    """Model and optimizer behind the Stateful protocol.

    DCP calls state_dict() when saving and load_state_dict() when loading, so
    the conversion to and from parallelism-independent keys lives in one place.
    """

    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer) -> None:
        self.model, self.optimizer = model, optimizer

    def state_dict(self) -> dict[str, Any]:
        model_state, optimizer_state = get_state_dict(self.model, self.optimizer)
        return {"model": model_state, "optim": optimizer_state}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        set_state_dict(
            self.model,
            self.optimizer,
            model_state_dict=state_dict["model"],
            optim_state_dict=state_dict["optim"],
        )


def _train_step(model: nn.Module, optimizer: torch.optim.Optimizer, seed: int) -> None:
    x, y = _data(8)
    optimizer.zero_grad()
    nn.functional.mse_loss(model(x * seed), y).backward()
    optimizer.step()


def dcp_async_worker(rank: int, world_size: int, folder: str) -> dict[str, Any]:
    """Checkpoint asynchronously while training goes on; then restore."""
    model = _blocks(2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    _train_step(model, optimizer, seed=1)
    state = TrainState(model, optimizer)
    snapshot = copy.deepcopy(model.state_dict())
    # async_save first copies ("stages") the state to CPU memory, then writes
    # the files in a background thread. The next step may change the model
    # right away: the checkpoint holds the values from the moment of the call.
    future = dcp.async_save({"train": state}, checkpoint_id=str(Path(folder) / "async"))
    _train_step(model, optimizer, seed=2)
    metadata = future.result(timeout=_TIMEOUT)
    out: dict[str, Any] = {
        "async_save returned": type(future).__name__,
        "keys in checkpoint": sorted(metadata.state_dict_metadata)[:6],
    }
    moved = copy.deepcopy(model.state_dict())
    dcp.load({"train": state}, checkpoint_id=str(Path(folder) / "async"))
    out["restored = state at async_save call"] = all(
        torch.equal(v, snapshot[k]) for k, v in model.state_dict().items()
    )
    out["state after the overlapped step differed"] = any(
        not torch.equal(v, snapshot[k]) for k, v in moved.items()
    )
    out["Adam step restored"] = int(optimizer.state_dict()["state"][0]["step"])

    # The writer's options control the files: one file per thread and rank.
    writer = dcp.FileSystemWriter(
        str(Path(folder) / "threads"), single_file_per_rank=False, thread_count=2
    )
    dcp.save({"model": model.state_dict()}, storage_writer=writer)
    dist.barrier()
    out["files with single_file_per_rank=False"] = sorted(os.listdir(Path(folder) / "threads"))

    fsspec = optional_import("fsspec")
    if fsspec:
        # The same checkpoint through fsspec: any filesystem fsspec knows
        # (s3://, gs://, memory://, ...) works; file:// keeps it local here.
        url = (Path(folder) / "fsspec").as_uri()
        dcp.save({"model": model.state_dict()}, storage_writer=dcp.FsspecWriter(url))
        target = {"model": _blocks(2, width=4).state_dict()}
        dcp.load(target, storage_reader=dcp.FsspecReader(url))
        out["FsspecWriter/FsspecReader round trip"] = all(
            torch.equal(v, model.state_dict()[k]) for k, v in target["model"].items()
        )
    else:
        out["FsspecWriter/FsspecReader round trip"] = "skipped: fsspec is not installed"
    return out


@demo("async_save, Stateful objects, writer options, fsspec", slow=True)
def dcp_async(world_size: int = 2) -> list[dict[str, Any]]:
    """Save model and optimizer through a Stateful wrapper in the background,
    keep training meanwhile, and restore; then look at writer options."""
    with tempfile.TemporaryDirectory() as tmp:
        # Same folder for all ranks: each rank writes its own files into it.
        per_rank = parallel.launch(dcp_async_worker, world_size, (tmp,), timeout=_TIMEOUT)
    return [{"rank": rank, **facts} for rank, facts in enumerate(per_rank)]
