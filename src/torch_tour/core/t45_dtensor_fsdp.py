"""core/45 · DeviceMesh, DTensor and FSDP2.

Modern PyTorch parallelism is built from three layers. A `DeviceMesh` arranges
the ranks in an n-dimensional grid with named dimensions. A `DTensor` is one
logical tensor whose pieces live on the ranks of a mesh, described by a
placement per mesh dimension (Shard, Replicate, Partial). Tensor parallelism
and FSDP2 are then just rules for which placements a model's parameters and
activations get. Every demo here runs on CPU processes over gloo and compares
the distributed result with the single-process one.

Docs: https://docs.pytorch.org/docs/2.15/distributed.html#devicemesh
      https://docs.pytorch.org/docs/2.15/distributed.tensor.html
      https://docs.pytorch.org/docs/2.15/distributed.tensor.parallel.html
      https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html
"""

from __future__ import annotations

import contextlib
import copy
import io
import itertools
from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.tensor as dt
from torch import nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
)
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import (
    CPUOffloadPolicy,
    FSDPModule,
    MixedPrecisionPolicy,
    OffloadPolicy,
    fully_shard,
    register_fsdp_forward_method,
)
from torch.distributed.tensor import (
    DTensor,
    Partial,
    Placement,
    Replicate,
    Shard,
    distribute_module,
    distribute_tensor,
)
from torch.distributed.tensor.debug import CommDebugMode, visualize_sharding
from torch.distributed.tensor.experimental import implicit_replication, local_map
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

from torch_tour import parallel
from torch_tour.registry import Api, Topic, demo

_DT = "torch.distributed.tensor"
_TP = "torch.distributed.tensor.parallel"
_FSDP = "torch.distributed.fsdp"
_MESH = "torch.distributed.device_mesh"
_SD = "torch.distributed.checkpoint.state_dict"


def _alpha(name: str) -> Api:
    return Api(name, stability="alpha")


def _experimental(name: str) -> Api:
    return Api(name, stability="experimental")


TOPIC = Topic(
    id="core/45",
    title="DeviceMesh, DTensor and FSDP2",
    summary=(
        "Ranks arranged in a named grid, tensors spread over it with Shard, Replicate and "
        "Partial placements, tensor parallelism as a plan of placements for each layer, and "
        "FSDP2's per-parameter sharding with a training step that matches one process."
    ),
    apis=(
        Api(f"{_MESH}.init_device_mesh"),
        Api(f"{_MESH}.DeviceMesh"),
        Api(f"{_MESH}.DeviceMesh.mesh"),
        Api(f"{_MESH}.DeviceMesh.mesh_dim_names"),
        Api(f"{_MESH}.DeviceMesh.device_type"),
        Api(f"{_MESH}.DeviceMesh.get_group"),
        Api(f"{_MESH}.DeviceMesh.get_all_groups"),
        Api(f"{_MESH}.DeviceMesh.get_rank"),
        Api(f"{_MESH}.DeviceMesh.get_local_rank"),
        Api(f"{_MESH}.DeviceMesh.get_coordinate"),
        Api(f"{_MESH}.DeviceMesh.from_group"),
        _alpha(f"{_DT}.DTensor"),
        _alpha(f"{_DT}.DTensor.to_local"),
        _alpha(f"{_DT}.DTensor.full_tensor"),
        _alpha(f"{_DT}.DTensor.placements"),
        _alpha(f"{_DT}.DTensor.device_mesh"),
        _alpha(f"{_DT}.DTensor.redistribute"),
        _alpha(f"{_DT}.DTensor.from_local"),
        _alpha(f"{_DT}.distribute_tensor"),
        _alpha(f"{_DT}.distribute_module"),
        _alpha(f"{_DT}.placement_types.Shard"),
        _alpha(f"{_DT}.placement_types.Shard.local_shard_size_and_offset"),
        _alpha(f"{_DT}.placement_types.Replicate"),
        _alpha(f"{_DT}.placement_types.Partial"),
        _alpha(f"{_DT}.placement_types.Placement"),
        _alpha(f"{_DT}.placement_types.Placement.is_shard"),
        _alpha(f"{_DT}.placement_types.Placement.is_replicate"),
        _alpha(f"{_DT}.placement_types.Placement.is_partial"),
        _alpha(f"{_DT}.zeros"),
        _alpha(f"{_DT}.ones"),
        _alpha(f"{_DT}.full"),
        _alpha(f"{_DT}.empty"),
        _alpha(f"{_DT}.rand"),
        _alpha(f"{_DT}.randn"),
        _alpha(f"{_DT}.linspace"),
        _alpha(f"{_DT}.logspace"),
        _alpha(f"{_DT}.debug.CommDebugMode"),
        _alpha(f"{_DT}.debug.CommDebugMode.get_comm_counts"),
        _alpha(f"{_DT}.debug.CommDebugMode.get_total_counts"),
        _alpha(f"{_DT}.debug.visualize_sharding"),
        _alpha(f"{_DT}.experimental.implicit_replication"),
        _alpha(f"{_DT}.experimental.local_map"),
        _experimental(f"{_TP}.parallelize_module"),
        _experimental(f"{_TP}.ColwiseParallel"),
        _experimental(f"{_TP}.RowwiseParallel"),
        _experimental(f"{_TP}.SequenceParallel"),
        _experimental(f"{_TP}.PrepareModuleInput"),
        _experimental(f"{_TP}.PrepareModuleOutput"),
        _experimental(f"{_TP}.PrepareModuleInputOutput"),
        _experimental(f"{_TP}.loss_parallel"),
        Api(f"{_FSDP}.fully_shard"),
        Api(f"{_FSDP}.FSDPModule"),
        Api(f"{_FSDP}.FSDPModule.unshard"),
        Api(f"{_FSDP}.FSDPModule.reshard"),
        Api(f"{_FSDP}.FSDPModule.set_modules_to_forward_prefetch"),
        Api(f"{_FSDP}.FSDPModule.set_modules_to_backward_prefetch"),
        Api(f"{_FSDP}.FSDPModule.set_requires_gradient_sync"),
        Api(f"{_FSDP}.FSDPModule.set_reshard_after_forward"),
        Api(f"{_FSDP}.FSDPModule.set_reshard_after_backward"),
        Api(f"{_FSDP}.UnshardHandle"),
        Api(f"{_FSDP}.UnshardHandle.wait"),
        Api(f"{_FSDP}.MixedPrecisionPolicy"),
        Api(f"{_FSDP}.OffloadPolicy"),
        Api(f"{_FSDP}.CPUOffloadPolicy"),
        Api(f"{_FSDP}.register_fsdp_forward_method"),
        Api(f"{_SD}.get_model_state_dict"),
        Api(f"{_SD}.set_model_state_dict"),
        Api(f"{_SD}.get_optimizer_state_dict"),
        Api(f"{_SD}.StateDictOptions"),
    ),
    docs=(
        "https://docs.pytorch.org/tutorials/recipes/distributed_device_mesh.html",
        "https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html",
        "https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html",
    ),
)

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


def _attempt(fn: Callable[[], Any]) -> Any:
    """Run one part of a worker and keep its error text instead of failing the
    whole launch: which parts run on a CPU mesh is itself the lesson."""
    try:
        return fn()
    except (RuntimeError, AssertionError, ValueError, TypeError, NotImplementedError) as err:
        message = str(err).strip().splitlines()[0] if str(err).strip() else "(no message)"
        return f"{type(err).__name__}: {message[:160]}"


# ---------------------------------------------------------------------------
# DeviceMesh
# ---------------------------------------------------------------------------


def mesh_worker(rank: int, world_size: int, dp: int, tp: int) -> dict[str, Any]:
    """What one rank learns about its place in a dp x tp mesh."""
    # init_device_mesh creates one process group per row and per column, so
    # code can say "reduce over tp" instead of listing ranks by hand.
    mesh = init_device_mesh("cpu", (dp, tp), mesh_dim_names=("dp", "tp"))
    tp_group, dp_group = mesh.get_group("tp"), mesh.get_group("dp")
    # A collective on the tp group only adds up the ranks of this rank's row.
    value = torch.tensor([float(rank)])
    dist.all_reduce(value, group=tp_group)
    # Slicing by name gives a smaller mesh: this rank's row (or column).
    tp_mesh = mesh["tp"]
    # A mesh can also be wrapped around an existing group, for example WORLD.
    flat = DeviceMesh.from_group(dist.group.WORLD, "cpu")
    return {
        "rank": mesh.get_rank(),
        "coordinate (dp, tp)": tuple(mesh.get_coordinate()),
        "get_local_rank('dp'), ('tp')": (mesh.get_local_rank("dp"), mesh.get_local_rank("tp")),
        "ranks in my tp group": dist.get_process_group_ranks(tp_group),
        "ranks in my dp group": dist.get_process_group_ranks(dp_group),
        "sum of ranks over tp": value.item(),
        "mesh['tp'].mesh": tp_mesh.mesh.tolist(),
        "groups made (get_all_groups)": len(mesh.get_all_groups()),
        "mesh": mesh.mesh.tolist(),
        "names": mesh.mesh_dim_names,
        "size, size(0), size(1)": (mesh.size(), mesh.size(0), mesh.size(1)),
        "device_type": mesh.device_type,
        "from_group(WORLD).mesh": flat.mesh.tolist(),
    }


_PER_RANK = (
    "rank",
    "coordinate (dp, tp)",
    "get_local_rank('dp'), ('tp')",
    "ranks in my tp group",
    "ranks in my dp group",
    "sum of ranks over tp",
    "mesh['tp'].mesh",
    "groups made (get_all_groups)",
)


@demo("DeviceMesh: ranks in a named grid", slow=True, fast={"dp": 1, "tp": 2})
def device_mesh_layout(dp: int = 2, tp: int = 2) -> dict[str, Any]:
    """Arrange dp * tp processes as a 2-D mesh and ask each rank where it is.

    The usual layout for 2-D parallelism: tensor parallelism inside a row
    ("tp", ranks that talk a lot), data parallelism across rows ("dp").
    """
    # One process per mesh cell: a mesh must cover exactly the world size.
    per_rank = parallel.launch(mesh_worker, dp * tp, (dp, tp), timeout=_TIMEOUT)
    first = per_rank[0]
    return {
        "mesh": first["mesh"],
        "names": first["names"],
        "size, size(0), size(1)": first["size, size(0), size(1)"],
        "device_type": first["device_type"],
        "from_group(WORLD).mesh": first["from_group(WORLD).mesh"],
        "ranks": [{key: r[key] for key in _PER_RANK} for r in per_rank],
    }


# ---------------------------------------------------------------------------
# DTensor placements
# ---------------------------------------------------------------------------


def _placements() -> dict[str, list[Placement]]:
    return {"Shard(0)": [Shard(0)], "Shard(1)": [Shard(1)], "Replicate()": [Replicate()]}


def placements_worker(rank: int, world_size: int, rows: int, cols: int) -> dict[str, Any]:
    """Distribute one matrix in several ways and record the local pieces."""
    mesh = init_device_mesh("cpu", (world_size,))
    full = torch.arange(float(rows * cols)).reshape(rows, cols)
    out: dict[str, Any] = {"local": {}, "redistribute": {}}
    tensors: dict[str, DTensor] = {}
    for name, placements in _placements().items():
        # distribute_tensor takes a full tensor on every rank and keeps only
        # this rank's piece. The data comes from rank 0 (src_data_rank=0), so
        # ranks that hold different values still end up consistent.
        tensors[name] = distribute_tensor(full, mesh, placements)
    # Partial: every rank holds a summand and the logical value is their sum.
    # Hermite's identity splits integers exactly: sum_r floor((x + r) / n) = x.
    summand = torch.div(full + rank, world_size, rounding_mode="floor")
    tensors["Partial()"] = DTensor.from_local(summand, mesh, [Partial()])
    for name, tensor in tensors.items():
        out["local"][name] = tensor.to_local().clone()
        # full_tensor() gathers (or reduces) the pieces into the logical value.
        out.setdefault("full_tensor() correct", {})[name] = torch.equal(tensor.full_tensor(), full)
    for source, target in itertools.product(tensors, ["Shard(0)", "Shard(1)", "Replicate()"]):
        if source == target:
            continue
        mode = CommDebugMode()
        with mode:
            moved = tensors[source].redistribute(mesh, _placements()[target])
        out["redistribute"][(source, target)] = {
            "collectives": _comms(mode) or "none (local slicing)",
            "same logical tensor": torch.equal(moved.full_tensor(), full),
        }
    out["Replicate() -> Partial()"] = _attempt(
        lambda: tensors["Replicate()"].redistribute(mesh, [Partial()])
    )
    # Different values on every rank: only rank 0's survive distribute_tensor.
    mine = torch.full((world_size, 2), float(rank))
    out["distribute_tensor of rank-specific data"] = distribute_tensor(
        mine, mesh, [Shard(0)]
    ).full_tensor()
    if world_size == 4:
        # Two mesh dimensions, one placement each: rows split over dim 0 of the
        # mesh, columns over dim 1, so each rank holds one block.
        grid = init_device_mesh("cpu", (2, 2))
        block = distribute_tensor(full, grid, [Shard(0), Shard(1)])
        out["local"]["(Shard(0), Shard(1)) on 2x2"] = block.to_local().clone()
    return out


def _owner_map(name: str, rows: int, cols: int, world_size: int) -> torch.Tensor:
    """Which rank holds each element: -1 for every rank, -2 for a partial sum."""
    owner = torch.full((rows, cols), -1, dtype=torch.long)
    if name == "Partial()":
        return owner.fill_(-2)
    if name.startswith("Shard"):
        dim = int(name[6])
        for rank in range(world_size):
            # The same arithmetic DTensor uses: torch.chunk sizes, so the last
            # ranks get fewer (or no) rows when the size does not divide evenly.
            size, offset = Shard.local_shard_size_and_offset((rows, cols)[dim], world_size, rank)
            index = [slice(None), slice(None)]
            index[dim] = slice(offset, offset + size)
            owner[tuple(index)] = rank
    if name.startswith("(Shard(0), Shard(1))"):
        for rank in range(4):
            r0, n0 = Shard.local_shard_size_and_offset(rows, 2, rank // 2)
            c0, m0 = Shard.local_shard_size_and_offset(cols, 2, rank % 2)
            owner[n0 : n0 + r0, m0 : m0 + c0] = rank
    return owner


@demo("DTensor placements: Shard, Replicate, Partial", slow=True)
def dtensor_placements(world_size: int = 2, rows: int = 6, cols: int = 4) -> dict[str, Any]:
    """One logical matrix, four ways to spread it over the ranks, and which
    collective `redistribute` needs to go from one way to another."""
    if world_size < 2:
        raise ValueError("world_size must be at least 2")
    per_rank = parallel.launch(placements_worker, world_size, (rows, cols), timeout=_TIMEOUT)
    # The owner maps are computed here from the placement rules rather than
    # sent back: they follow from the shapes alone, which is the point.
    full = torch.arange(float(rows * cols)).reshape(rows, cols)
    names = list(per_rank[0]["local"])
    return {
        "global": full,
        "placements": {
            name: {
                "owner": _owner_map(name, rows, cols, world_size),
                "local": [r["local"][name] for r in per_rank],
                "local shapes": [tuple(r["local"][name].shape) for r in per_rank],
            }
            for name in names
        },
        "full_tensor() correct": per_rank[0]["full_tensor() correct"],
        "redistribute": [
            {"from": src, "to": dst, **facts}
            for (src, dst), facts in per_rank[0]["redistribute"].items()
        ],
        "Replicate() -> Partial()": per_rank[0]["Replicate() -> Partial()"],
        "distribute_tensor of rank-specific data": per_rank[0][
            "distribute_tensor of rank-specific data"
        ],
        "placement predicates": {
            "Shard(0).is_shard()": Shard(0).is_shard(),
            "Shard(0).is_shard(dim=1)": Shard(0).is_shard(dim=1),
            "Replicate().is_replicate()": Replicate().is_replicate(),
            "Partial().is_partial()": Partial().is_partial(),
            "Partial('max').reduce_op": Partial("max").reduce_op,
        },
    }


# ---------------------------------------------------------------------------
# Operations on DTensors
# ---------------------------------------------------------------------------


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


@demo("Operations on DTensors equal the single-process result", slow=True)
def dtensor_ops(world_size: int = 2) -> dict[str, Any]:
    """A small computation with autograd on sharded inputs, compared with the
    same computation on ordinary tensors, plus the helpers around DTensor."""
    per_rank = parallel.launch(ops_worker, world_size, timeout=_TIMEOUT)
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


# ---------------------------------------------------------------------------
# distribute_module
# ---------------------------------------------------------------------------


def distribute_module_worker(rank: int, world_size: int) -> dict[str, Any]:
    """Shard a Linear layer's parameters by hand with distribute_module."""
    mesh = init_device_mesh("cpu", (world_size,))
    layer = _mlp((4, 6))[0]
    reference = copy.deepcopy(layer)

    def partition(name: str, module: nn.Module, device_mesh: DeviceMesh) -> None:
        # Called for every submodule: replace each parameter by a DTensor
        # parameter. Shard(0) of a Linear weight splits the output features.
        for key, param in list(module.named_parameters(recurse=False)):
            sharded = nn.Parameter(distribute_tensor(param, device_mesh, [Shard(0)]))
            module.register_parameter(key, sharded)

    def prepare_input(module: nn.Module, inputs: tuple, device_mesh: DeviceMesh) -> tuple:
        # Plain inputs become replicated DTensors so the DTensor math applies.
        return tuple(DTensor.from_local(x, device_mesh, [Replicate()]) for x in inputs)

    def prepare_output(module: nn.Module, output: DTensor, device_mesh: DeviceMesh):
        # Back to an ordinary, complete tensor for code that knows no DTensor.
        return output.redistribute(device_mesh, [Replicate()]).to_local()

    model = distribute_module(layer, mesh, partition, prepare_input, prepare_output)
    x = _data(3, 4, seed=5)
    with torch.no_grad():
        y = model(x)
    return {
        "type(weight)": type(model.weight).__name__,
        "weight placements": str(model.weight.placements),
        "local weight shape": tuple(model.weight.to_local().shape),
        "output type": type(y).__name__,
        "max |output - reference|": float((y - reference(x).detach()).abs().max()),
    }


@demo("distribute_module: shard any module by hand", slow=True)
def distribute_module_demo(world_size: int = 2) -> list[dict[str, Any]]:
    """The low-level tool under tensor parallelism: a partition function for
    the parameters and hooks that convert inputs and outputs."""
    # Each rank reports its own shard; the output is complete on every rank
    # because the output hook replicates it.
    per_rank = parallel.launch(distribute_module_worker, world_size, timeout=_TIMEOUT)
    return [{"rank": rank, **facts} for rank, facts in enumerate(per_rank)]


# ---------------------------------------------------------------------------
# Tensor parallelism
# ---------------------------------------------------------------------------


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


@demo("Tensor parallelism: parallelize_module plans", slow=True)
def tensor_parallel(world_size: int = 2) -> dict[str, Any]:
    """Each plan maps module names to a parallel style; every output is
    compared with the unparallelized model on the same input."""
    per_rank = parallel.launch(tensor_parallel_worker, world_size, timeout=_TIMEOUT)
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


# ---------------------------------------------------------------------------
# FSDP2
# ---------------------------------------------------------------------------


def _shard_layers(model: nn.Sequential, mesh: DeviceMesh, **options: Any) -> nn.Sequential:
    """fully_shard bottom-up: each Linear is its own communication group, the
    root collects what is left. Root-only sharding would gather everything at
    once and leave nothing to overlap."""
    for layer in model:
        if isinstance(layer, nn.Linear):
            fully_shard(layer, mesh=mesh, **options)
    fully_shard(model, mesh=mesh, **options)
    return model


def _batch(step: int, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The global batch of one step; each rank uses its slice."""
    x = _data(size, 4, seed=100 + step)
    return x, torch.sin(x.sum(dim=1, keepdim=True)).expand(-1, 3) * 0.5


def fsdp_train_worker(
    rank: int, world_size: int, steps: int, batch_size: int, lr: float, tensorboard: bool
) -> dict[str, Any]:
    """FSDP2 training on this rank's slice of every global batch."""
    mesh = init_device_mesh("cpu", (world_size,))
    model = _shard_layers(_mlp((4, 16, 16, 3)), mesh)
    shards = [
        {
            "parameter": name,
            "global shape": tuple(p.shape),
            f"rank {rank} shape": tuple(p.to_local().shape),
            f"rank {rank} elements": p.to_local().numel(),
            "placements": str(p.placements),
        }
        for name, p in model.named_parameters()
    ]
    # The optimizer sees the sharded DTensor parameters: its state (here none
    # for SGD, two buffers for Adam) is sharded the same way for free.
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    writer = None
    if tensorboard and rank == 0:
        from torch_tour import tb

        writer = tb.make_writer("core/45", run=f"fsdp2-{world_size}proc")
    losses = []
    for step in range(steps):
        x, y = _batch(step, batch_size * world_size)
        mine = slice(rank * batch_size, (rank + 1) * batch_size)
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(model(x[mine]), y[mine])
        # Backward reduce-scatters: each rank receives the averaged gradient of
        # its own shard only, which is exactly what its optimizer step needs.
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        parallel.report({"kind": "step", "rank": rank, "step": step + 1, "loss": losses[-1]})
        if writer is not None:
            writer.add_scalar("train/loss_rank0", losses[-1], step + 1)
    if writer is not None:
        writer.close()
    return {
        "shards": shards,
        "losses": losses,
        # full_tensor() all-gathers; fine for a check, wasteful in real training.
        "parameters": torch.cat([p.detach().full_tensor().flatten() for p in model.parameters()]),
    }


@demo("FSDP2: fully_shard training equals one process", slow=True, fast={"steps": 4})
def fsdp2_training(
    world_size: int = 2,
    steps: int = 30,
    batch_size: int = 8,
    lr: float = 0.1,
    tensorboard: bool = False,
):
    """Train a small MLP with `fully_shard` and yield one record per rank and
    step, then a summary with the shard layout and the comparison against the
    same training in one process on the full global batches."""
    args = (steps, batch_size, lr, tensorboard)
    finals: dict[int, dict[str, Any]] = {}
    for event in parallel.stream(fsdp_train_worker, world_size, args, timeout=_TIMEOUT):
        if event.final:
            finals[event.rank] = event.value
        else:
            yield event.value
    reference = _mlp((4, 16, 16, 3))
    optimizer = torch.optim.SGD(reference.parameters(), lr=lr)
    reference_losses = []
    for step in range(steps):
        x, y = _batch(step, batch_size * world_size)
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(reference(x), y)
        loss.backward()
        optimizer.step()
        reference_losses.append(loss.item())
    flat = torch.cat([p.detach().flatten() for p in reference.parameters()])
    shards = finals[0]["shards"]
    for rank in range(1, world_size):
        for row, other in zip(shards, finals[rank]["shards"], strict=True):
            row[f"rank {rank} shape"] = other[f"rank {rank} shape"]
            row[f"rank {rank} elements"] = other[f"rank {rank} elements"]
    yield {
        "kind": "summary",
        "shards": shards,
        # Uneven dim-0 sizes are split like torch.chunk: the last rank may hold less.
        "parameter elements per rank": [
            sum(row.pop(f"rank {r} elements") for row in shards) for r in range(world_size)
        ],
        "max parameter difference to single process": float(
            (finals[0]["parameters"] - flat).abs().max()
        ),
        "reference losses": reference_losses,
    }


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


@demo("FSDP2: when parameters are sharded, unshard, reshard, prefetch", slow=True)
def fsdp2_lifecycle(world_size: int = 2) -> dict[str, Any]:
    """Parameter types at each moment of an FSDP2 step, gradient accumulation
    without communication, prefetching, and hooking a method other than forward."""
    # All ranks go through the same states in lockstep, so rank 0 speaks for them.
    return parallel.launch(fsdp_lifecycle_worker, world_size, timeout=_TIMEOUT)[0]


def fsdp_policies_worker(rank: int, world_size: int) -> list[dict[str, Any]]:
    """The same model under different mixed-precision and offload policies."""
    mesh = init_device_mesh("cpu", (world_size,))
    x = _data(4, 4, seed=10)
    reference = _mlp((4, 6, 3))(x).detach()
    policies: dict[str, dict[str, Any]] = {
        "default (no policy)": {},
        "MixedPrecisionPolicy(param_dtype=bfloat16)": {
            # Compute in bf16 but keep the sharded master weights, gradients
            # and optimizer state in float32, and reduce gradients in float32.
            "mp_policy": MixedPrecisionPolicy(
                param_dtype=torch.bfloat16, reduce_dtype=torch.float32
            )
        },
        "... + output_dtype=float32": {
            "mp_policy": MixedPrecisionPolicy(
                param_dtype=torch.bfloat16, output_dtype=torch.float32
            )
        },
        "OffloadPolicy() (the default: nothing offloaded)": {"offload_policy": OffloadPolicy()},
        "CPUOffloadPolicy(pin_memory=False)": {
            # Sharded parameters, gradients and the optimizer step live on the
            # CPU; only the unsharded copies go to the accelerator for compute.
            "offload_policy": CPUOffloadPolicy(pin_memory=False)
        },
        "CPUOffloadPolicy() (pin_memory=True)": {"offload_policy": CPUOffloadPolicy()},
    }
    rows = []
    for name, options in policies.items():

        def run(options: dict[str, Any] = options) -> dict[str, Any]:
            model = _shard_layers(_mlp((4, 6, 3)), mesh, **options)
            out = model(x)
            out.float().sum().backward()
            torch.optim.SGD(model.parameters(), lr=0.1).step()
            return {
                "output dtype": str(out.dtype).replace("torch.", ""),
                "sharded parameter dtype": str(model[0].weight.dtype).replace("torch.", ""),
                "gradient dtype": str(model[0].weight.grad.dtype).replace("torch.", ""),
                "parameter device": str(model[0].weight.device),
                "max |output - float32 model|": float(
                    (out.detach().float() - reference).abs().max()
                ),
            }

        result = _attempt(run)
        rows.append({"policy": name, **(result if isinstance(result, dict) else {"error": result})})
    return rows


@demo("FSDP2 policies: mixed precision and CPU offload", slow=True)
def fsdp2_policies(world_size: int = 2) -> list[dict[str, Any]]:
    """Run one step under each policy and report the dtypes and devices that result.

    Pinned memory needs an accelerator, so `CPUOffloadPolicy()` with its
    default `pin_memory=True` fails on a CPU-only machine; the table says so.
    """
    # Errors are caught per policy inside the worker, so one policy that cannot
    # run here does not hide the others.
    return parallel.launch(fsdp_policies_worker, world_size, timeout=_TIMEOUT)[0]


def fsdp_state_dict_worker(rank: int, world_size: int) -> dict[str, Any]:
    """Sharded and full state dicts of an FSDP2 model and its optimizer."""
    mesh = init_device_mesh("cpu", (world_size,))
    model = _shard_layers(_mlp((4, 6, 3)), mesh)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    model(_data(4, 4, seed=11)).sum().backward()
    optimizer.step()
    out: dict[str, Any] = {}
    # model.state_dict() keeps the original names and holds DTensors: each
    # rank saves only its shard, with no communication.
    out["model.state_dict()"] = {
        k: f"{type(v).__name__} local {tuple(v.to_local().shape)}"
        for k, v in model.state_dict().items()
    }
    optim_state = get_optimizer_state_dict(model, optimizer)
    first = optim_state["state"]["0.weight"]
    out["optimizer state of 0.weight"] = {k: type(v).__name__ for k, v in first.items()}
    # A full state dict gathers every parameter. With cpu_offload=True only
    # rank 0 keeps it, so N processes do not each hold a full copy in memory.
    full = get_model_state_dict(
        model, options=StateDictOptions(full_state_dict=True, cpu_offload=True)
    )
    out["full state dict on this rank"] = {k: tuple(v.shape) for k, v in full.items()}
    fresh = _shard_layers(_mlp((4, 6, 3), seed=99), mesh)
    # Load the full dict from rank 0 only; the other ranks pass {} and receive
    # their shards by broadcast.
    set_model_state_dict(
        fresh, full, options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True)
    )
    out["restored model equals the original"] = all(
        torch.equal(a.full_tensor(), b.full_tensor())
        for a, b in zip(model.parameters(), fresh.parameters(), strict=True)
    )
    return out


@demo("FSDP2 state dicts: sharded by default, full on request", slow=True)
def fsdp2_state_dict(world_size: int = 2) -> list[dict[str, Any]]:
    """What each rank holds in a sharded and in a full state dict, and a
    restore that broadcasts a full state dict from rank 0."""
    # Per rank, because what a rank holds is exactly what differs here.
    per_rank = parallel.launch(fsdp_state_dict_worker, world_size, timeout=_TIMEOUT)
    return [{"rank": rank, **facts} for rank, facts in enumerate(per_rank)]
