"""torchrec/05 · Sharding, distributed training and inference.

Embedding tables outgrow one device long before the rest of a recommender
does, so torchrec splits them: whole tables to different ranks (table-wise),
columns or rows of one table to several ranks, or a copy everywhere (data
parallel) for small tables. A planner estimates the memory and time of every
option and picks a plan; DistributedModelParallel applies it, wraps the dense
part in DistributedDataParallel and routes every feature to the rank that
owns its table with all-to-all collectives. This topic plans for CPU and for a
hypothetical GPU cluster, trains on 2 CPU processes over gloo and checks the
result against one process, then quantizes and shards a model for inference.

Docs: https://meta-pytorch.org/torchrec/planner-api-reference.html
      https://meta-pytorch.org/torchrec/model-parallel-api-reference.html
      https://meta-pytorch.org/torchrec/inference-api-reference.html
      https://docs.pytorch.org/tutorials/intermediate/torchrec_intro_tutorial.html
"""

from __future__ import annotations

import copy
import warnings
from typing import Any

import torch
import torch.nn.functional as F

from torch_tour import parallel
from torch_tour.ecosystem.torchrec.t01_sparse import import_torchrec, quiet_torchrec_logs
from torch_tour.env import Unavailable
from torch_tour.registry import Api, Topic, demo

jagged = import_torchrec("torchrec.sparse.jagged_tensor")
configs = import_torchrec("torchrec.modules.embedding_configs")
modules = import_torchrec("torchrec.modules.embedding_modules")
dlrm = import_torchrec("torchrec.models.dlrm")
planner = import_torchrec("torchrec.distributed.planner")
planner_types = import_torchrec("torchrec.distributed.planner.types")
enumerators = import_torchrec("torchrec.distributed.planner.enumerators")
partitioners = import_torchrec("torchrec.distributed.planner.partitioners")
proposers = import_torchrec("torchrec.distributed.planner.proposers")
reservations = import_torchrec("torchrec.distributed.planner.storage_reservations")
estimators = import_torchrec("torchrec.distributed.planner.shard_estimators")
embeddingbag = import_torchrec("torchrec.distributed.embeddingbag")
model_parallel = import_torchrec("torchrec.distributed.model_parallel")
dist_types = import_torchrec("torchrec.distributed.types")
global_settings = import_torchrec("torchrec.distributed.global_settings")
inference = import_torchrec("torchrec.inference.modules")
keyed = import_torchrec("torchrec.optim.keyed")
optimizers = import_torchrec("torchrec.optim.optimizers")
fbgemm_configs = import_torchrec("fbgemm_gpu.split_embedding_configs")

_SRC = "https://github.com/meta-pytorch/torchrec/blob/v1.10.0/torchrec/"
_PL = "torchrec.distributed.planner"
_PLANNER_TYPES_LOG = "torchrec.distributed.planner.types"


def _src(name: str, file: str) -> Api:
    """An API the docs site does not document: link its source file instead."""
    return Api(name, url=_SRC + file)


TOPIC = Topic(
    id="torchrec/05",
    title="Sharding, distributed training and inference",
    summary=(
        "The planner's pipeline (topology, storage reservation, enumerator with perf and "
        "storage estimators, proposer, partitioner) and the ShardingPlan it returns, drawn "
        "per rank; DistributedModelParallel on 2 CPU processes over gloo, checked against "
        "one process; and quantize_inference_model plus shard_quant_model for CPU inference."
    ),
    requires=("lib:torchrec",),
    apis=(
        Api(f"{_PL}.planners.EmbeddingShardingPlanner"),
        Api(f"{_PL}.planners.EmbeddingShardingPlanner.plan"),
        Api(f"{_PL}.planners.EmbeddingShardingPlanner.collective_plan"),
        Api(f"{_PL}.planners.EmbeddingShardingPlanner.get_search_space"),
        Api(f"{_PL}.planners.EmbeddingShardingPlanner.get_selected_options"),
        _src(f"{_PL}.types.Topology", "distributed/planner/types.py"),
        _src(f"{_PL}.types.TopologyFactory", "distributed/planner/types.py"),
        _src(f"{_PL}.types.TrainerConfig", "distributed/planner/types.py"),
        _src(f"{_PL}.types.HardwareConfig", "distributed/planner/types.py"),
        _src(f"{_PL}.types.KernelConfig", "distributed/planner/types.py"),
        _src(f"{_PL}.types.ParameterConstraints", "distributed/planner/types.py"),
        _src(f"{_PL}.types.ShardingOption", "distributed/planner/types.py"),
        Api(f"{_PL}.enumerators.EmbeddingEnumerator"),
        Api(f"{_PL}.enumerators.EmbeddingEnumerator.enumerate"),
        Api(f"{_PL}.shard_estimators.EmbeddingPerfEstimator"),
        Api(f"{_PL}.shard_estimators.EmbeddingStorageEstimator"),
        Api(f"{_PL}.proposers.GreedyProposer"),
        Api(f"{_PL}.proposers.GreedyProposer.load"),
        Api(f"{_PL}.proposers.GreedyProposer.propose"),
        Api(f"{_PL}.proposers.GreedyProposer.feedback"),
        Api(f"{_PL}.partitioners.GreedyPerfPartitioner"),
        Api(f"{_PL}.partitioners.GreedyPerfPartitioner.partition"),
        Api(f"{_PL}.storage_reservations.HeuristicalStorageReservation"),
        Api(f"{_PL}.storage_reservations.HeuristicalStorageReservation.last_reserved_topology"),
        _src(
            f"{_PL}.storage_reservations.FixedPercentageStorageReservation",
            "distributed/planner/storage_reservations.py",
        ),
        Api("torchrec.distributed.types.ShardingPlan"),
        Api("torchrec.distributed.types.ShardingPlan.plan"),
        Api("torchrec.distributed.types.ShardingPlan.get_plan_for_module"),
        _src("torchrec.distributed.types.ShardingType", "distributed/types.py"),
        _src("torchrec.distributed.types.ParameterSharding", "distributed/types.py"),
        _src(
            "torchrec.distributed.embeddingbag.EmbeddingBagCollectionSharder",
            "distributed/embeddingbag.py",
        ),
        _src(
            "torchrec.distributed.embeddingbag.ShardedEmbeddingBagCollection",
            "distributed/embeddingbag.py",
        ),
        Api("torchrec.distributed.model_parallel.DistributedModelParallel"),
        Api("torchrec.distributed.model_parallel.DistributedModelParallel.module"),
        Api("torchrec.distributed.model_parallel.DistributedModelParallel.state_dict"),
        Api("torchrec.distributed.model_parallel.DistributedModelParallel.named_parameters"),
        _src("torchrec.optim.optimizers.in_backward_optimizer_filter", "optim/optimizers.py"),
        _src("torchrec.optim.keyed.CombinedOptimizer", "optim/keyed.py"),
        _src(
            "torchrec.distributed.global_settings.set_propogate_device",
            "distributed/global_settings.py",
        ),
        Api("torchrec.inference.modules.quantize_inference_model"),
        Api("torchrec.inference.modules.shard_quant_model"),
    ),
    docs=(
        "https://meta-pytorch.org/torchrec/planner-api-reference.html",
        "https://meta-pytorch.org/torchrec/model-parallel-api-reference.html",
        "https://meta-pytorch.org/torchrec/inference-api-reference.html",
        "https://docs.pytorch.org/tutorials/intermediate/torchrec_intro_tutorial.html",
        "https://docs.pytorch.org/FBGEMM/",
    ),
)


def make_topology(world_size: int, compute_device: str, hbm_gb: float = 16.0) -> Any:
    """A Topology built the way torchrec asks for: through TopologyFactory.

    Constructing Topology directly still works but logs a warning. Nothing
    here touches a device: "cuda" only selects the cost model and the
    sharding options of a GPU cluster, so a GPU plan can be made on a laptop.
    """
    return planner_types.TopologyFactory.create_topology(
        trainer_config=planner_types.TrainerConfig(world_size=world_size),
        hardware_config=planner_types.HardwareConfig(
            hbm_cap_bytes=int(hbm_gb * 1024**3) if compute_device == "cuda" else None
        ),
        kernel_config=planner_types.KernelConfig(compute_device=compute_device),
    )


TABLE_ROWS = (2_000_000, 500_000, 100_000, 20_000, 1_000)


def _tables(rows: tuple[int, ...] = TABLE_ROWS, dim: int = 64) -> Any:
    """Tables of very different sizes, as in a real model. Built on the meta
    device: the planner needs shapes only, so no memory is allocated."""
    return modules.EmbeddingBagCollection(
        tables=[
            configs.EmbeddingBagConfig(
                name=f"t{i}", embedding_dim=dim, num_embeddings=n, feature_names=[f"f{i}"]
            )
            for i, n in enumerate(rows)
        ],
        device=torch.device("meta"),
    )


def _plan_rows(plan: Any) -> list[dict[str, Any]]:
    """Every shard of every table: which rank, which rows and columns."""
    rows = []
    for table, sharding in plan.get_plan_for_module("").items():
        for shard in sharding.sharding_spec.shards:
            rows.append(
                {
                    "table": table,
                    "sharding type": sharding.sharding_type,
                    "kernel": sharding.compute_kernel,
                    "rank": shard.placement.rank(),
                    "rows": f"{shard.shard_offsets[0]}..{shard.shard_offsets[0] + shard.shard_sizes[0]}",
                    "cols": f"{shard.shard_offsets[1]}..{shard.shard_offsets[1] + shard.shard_sizes[1]}",
                    "shard_offsets": list(shard.shard_offsets),
                    "shard_sizes": list(shard.shard_sizes),
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


@demo("EmbeddingShardingPlanner: a plan for CPU or for a GPU cluster")
def sharding_plan(
    world_size: int = 4,
    compute_device: str = "cpu",
    force: str = "auto",
    reservation: str = "fixed",
    dim: int = 64,
) -> dict[str, Any]:
    """Ask the planner where every table should live.

    `force` restricts all tables to one sharding type through
    ParameterConstraints ("auto" lets the planner choose). The sharder decides
    what is possible per device: on CPU only data_parallel, table_wise,
    column_wise and table_column_wise exist; row-wise variants need GPUs.
    """
    sharder = embeddingbag.EmbeddingBagCollectionSharder()
    supported = sharder.sharding_types(compute_device)
    if force != "auto" and force not in supported:
        raise Unavailable(
            f"The EmbeddingBagCollectionSharder offers no {force!r} sharding for compute "
            f"device {compute_device!r}; it offers {supported}.",
            "Pick compute_device='cuda' to see GPU-only sharding types (planning needs no GPU).",
        )
    constraints = (
        {f"t{i}": planner.ParameterConstraints(sharding_types=[force]) for i in range(5)}
        if force != "auto"
        else None
    )
    topology = make_topology(world_size, compute_device)
    if reservation == "heuristical":
        with warnings.catch_warnings():
            # Its constructor warns that it over-estimates dense memory and
            # recommends FixedPercentageStorageReservation.
            warnings.simplefilter("ignore", FutureWarning)
            # The "model" here is the embedding collection alone: no dense
            # tensors to estimate, which also avoids its dry-run warning.
            policy = reservations.HeuristicalStorageReservation(
                percentage=0.15, dense_tensor_estimate=0
            )
    else:
        policy = reservations.FixedPercentageStorageReservation(percentage=0.15)
    plan_maker = planner.EmbeddingShardingPlanner(
        topology=topology,
        batch_size=512,
        constraints=constraints,
        storage_reservation=policy,
    )
    plan = plan_maker.plan(_tables(dim=dim), [sharder])
    selected = plan_maker.get_selected_options()
    memory = "hbm" if compute_device == "cuda" else "ddr"
    per_rank = [0.0] * world_size
    perf = [0.0] * world_size
    for option in selected:
        for shard in option.shards:
            per_rank[shard.rank] += getattr(shard.storage, memory) / 1024**2
            perf[shard.rank] += shard.perf.total
    reserved = policy.last_reserved_topology if reservation == "heuristical" else None
    return {
        "plan text": str(plan),
        "shards": _plan_rows(plan),
        "memory per rank (MiB)": per_rank,
        "estimated time per rank (ms)": [p * 1000 for p in perf],
        "facts": {
            "sharding types offered on " + compute_device: supported,
            "options considered (get_search_space)": len(plan_maker.get_search_space()),
            "isinstance(plan, ShardingPlan)": isinstance(plan, dist_types.ShardingPlan),
            "plan.plan keys (module paths)": list(plan.plan),
            "ParameterSharding of t0": type(plan.get_plan_for_module("")["t0"]).__name__,
            "sharding types chosen": sorted({o.sharding_type for o in selected}),
            "ShardingType values": [t.value for t in dist_types.ShardingType][:7],
            "memory counted": memory.upper(),
            "reserved per device (heuristical, GiB)": (
                round(getattr(reserved.devices[0].storage, memory) / 1024**3, 2)
                if reserved is not None
                else "only recorded by HeuristicalStorageReservation"
            ),
        },
    }


@demo("Inside the planner: enumerate, propose, partition")
def planner_pipeline(
    compute_device: str = "cuda", world_size: int = 4, table: str = "t0", proposals: int = 4
) -> dict[str, Any]:
    """Run the planner's stages one by one instead of calling plan().

    1. A storage reservation keeps a share of each device for everything
       that is not an embedding (dense parameters, activations).
    2. The enumerator lists every (sharding type, compute kernel) option per
       table; the estimators attach an estimated time and memory to each shard.
    3. The proposer picks one option per table, the partitioner assigns its
       shards to ranks, and the score (the slowest rank) is fed back so the
       proposer can try the next combination.
    """
    topology = make_topology(world_size, compute_device)
    sharders = [embeddingbag.EmbeddingBagCollectionSharder()]
    module = _tables()
    reserved = reservations.FixedPercentageStorageReservation(percentage=0.15).reserve(
        topology, 512, module, sharders
    )
    enumerator = enumerators.EmbeddingEnumerator(
        topology=reserved,
        batch_size=512,
        estimator=[
            estimators.EmbeddingPerfEstimator(reserved),
            estimators.EmbeddingStorageEstimator(reserved),
        ],
    )
    options = enumerator.enumerate(module, sharders)
    memory = "hbm" if compute_device == "cuda" else "ddr"
    table_options = [
        {
            "sharding type": o.sharding_type,
            "kernel": o.compute_kernel,
            "shards": len(o.shards),
            "estimated ms": round(o.total_perf * 1000, 3),
            "HBM MiB": round(o.total_storage.hbm / 1024**2, 1),
            "DDR MiB": round(o.total_storage.ddr / 1024**2, 1),
        }
        for o in options
        if o.name == table
    ]
    proposer = proposers.GreedyProposer()
    proposer.load(options)
    partitioner = partitioners.GreedyPerfPartitioner()
    tried = []
    for _ in range(proposals):
        proposal = proposer.propose()
        if proposal is None:
            break
        try:
            placed = partitioner.partition(copy.deepcopy(proposal), reserved)
        except Exception as err:  # the planner's own loop treats this as "does not fit"
            proposer.feedback(partitionable=False)
            tried.append({"proposal": [o.sharding_type for o in proposal], "result": str(err)[:80]})
            continue
        load = [0.0] * world_size
        for option in placed:
            for shard in option.shards:
                load[shard.rank] += shard.perf.total
        rating = max(load)
        proposer.feedback(
            partitionable=True, plan=placed, perf_rating=rating, storage_constraint=reserved
        )
        tried.append(
            {
                "proposal": ", ".join(f"{o.name}:{o.sharding_type}" for o in placed),
                "slowest rank (ms)": round(rating * 1000, 3),
                "memory used per rank (MiB)": [
                    round(
                        sum(
                            getattr(s.storage, memory)
                            for o in placed
                            for s in o.shards
                            if s.rank == r
                        )
                        / 1024**2
                    )
                    for r in range(world_size)
                ],
            }
        )
    return {
        "options": table_options,
        "proposals": tried,
        "facts": {
            "options in the search space": len(options),
            f"options for {table}": len(table_options),
            "device memory before reservation (GiB)": round(
                getattr(topology.devices[0].storage, memory) / 1024**3, 2
            ),
            "after reserving 15% (GiB)": round(
                getattr(reserved.devices[0].storage, memory) / 1024**3, 2
            ),
            "isinstance(option, ShardingOption)": isinstance(
                options[0], planner_types.ShardingOption
            ),
        },
    }


# ---------------------------------------------------------------------------
# DistributedModelParallel on CPU processes
# ---------------------------------------------------------------------------


def _model(seed: int = 0) -> Any:
    torch.manual_seed(seed)
    tables = [
        configs.EmbeddingBagConfig(
            name=f"t{i}", embedding_dim=16, num_embeddings=40 + 20 * i, feature_names=[f"f{i}"]
        )
        for i in range(4)
    ]
    return dlrm.DLRM(
        embedding_bag_collection=modules.EmbeddingBagCollection(tables=tables),
        dense_in_features=3,
        dense_arch_layer_sizes=[8, 16],
        over_arch_layer_sizes=[8, 1],
    )


def _batch(step: int, rank: int, size: int = 8) -> tuple[torch.Tensor, Any, torch.Tensor]:
    """A deterministic batch per (step, rank), so one process can rebuild all of them."""
    g = torch.Generator().manual_seed(1000 * step + rank)
    lengths = torch.randint(1, 3, (4 * size,), generator=g, dtype=torch.int32)
    values = torch.randint(0, 40, (int(lengths.sum()),), generator=g)
    kjt = jagged.KeyedJaggedTensor.from_lengths_sync(
        keys=[f"f{i}" for i in range(4)], values=values, lengths=lengths
    )
    return torch.randn(size, 3, generator=g), kjt, torch.randint(0, 2, (size,), generator=g).float()


def _copy_into(state: dict[str, Any], full: dict[str, torch.Tensor]) -> None:
    """Load an unsharded state_dict into a sharded one: each rank copies its slice."""
    with torch.no_grad():
        for key, value in state.items():
            source = full[key]
            if hasattr(value, "local_shards"):
                for shard in value.local_shards():
                    (r0, c0), (nr, nc) = shard.metadata.shard_offsets, shard.metadata.shard_sizes
                    shard.tensor.copy_(source[r0 : r0 + nr, c0 : c0 + nc])
            else:
                value.copy_(source)


def dmp_worker(rank: int, world_size: int, sharding_type: str, steps: int, lr: float) -> dict:
    """Runs on every rank (a top-level function, so spawn can import it)."""
    # Library notices (deprecated DDP arguments, root-logger messages) would
    # repeat once per rank; only this worker's own process is affected.
    with quiet_torchrec_logs(), warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return _dmp_train(rank, world_size, sharding_type, steps, lr)


def _dmp_train(rank: int, world_size: int, sharding_type: str, steps: int, lr: float) -> dict:
    import torch.distributed as dist

    model = _model()
    full = copy.deepcopy(model.state_dict())
    # fused_params configure the optimizer that FBGEMM runs inside the
    # embedding kernel's backward pass: the table gradient is never materialised.
    sharder = embeddingbag.EmbeddingBagCollectionSharder(
        fused_params={"optimizer": fbgemm_configs.EmbOptimType.EXACT_SGD, "learning_rate": lr}
    )
    constraints = {
        # min_partition=8 lets the 16 columns split into two column shards.
        f"t{i}": planner.ParameterConstraints(sharding_types=[sharding_type], min_partition=8)
        for i in range(4)
    }
    plan = planner.EmbeddingShardingPlanner(
        topology=make_topology(world_size, "cpu"),
        constraints=constraints,
        storage_reservation=reservations.FixedPercentageStorageReservation(percentage=0.15),
    ).collective_plan(model, [sharder], dist.GroupMember.WORLD)
    dmp = model_parallel.DistributedModelParallel(
        model, device=torch.device("cpu"), plan=plan, sharders=[sharder]
    )
    # Sharding creates new storage; copy the start weights so that the result
    # can be compared with a single process starting from the same model.
    _copy_into(dmp.state_dict(), full)
    dense = keyed.KeyedOptimizerWrapper(
        dict(optimizers.in_backward_optimizer_filter(dmp.named_parameters())),
        lambda params: torch.optim.SGD(params, lr=lr),
    )
    optimizer = keyed.CombinedOptimizer([dmp.fused_optimizer, dense])
    for step in range(steps):
        x, kjt, y = _batch(step, rank)
        loss = F.binary_cross_entropy_with_logits(dmp(x, kjt).squeeze(-1), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        parallel.report({"step": step + 1, "loss": loss.item()})
    local = {}
    for key, value in dmp.state_dict().items():
        if hasattr(value, "local_shards"):
            local[key] = [
                (list(s.metadata.shard_offsets), s.tensor.detach().clone())
                for s in value.local_shards()
            ]
        else:
            local[key] = value.detach().clone()
    ebc = dmp.module.sparse_arch.embedding_bag_collection
    # DMP swapped the EmbeddingBagCollection for its sharded counterpart.
    sharded = (
        f"{type(ebc).__name__} (ShardedEmbeddingBagCollection: "
        + str(isinstance(ebc, embeddingbag.ShardedEmbeddingBagCollection))
        + ")"
    )
    return {
        "state": local,
        "plan": str(plan),
        "wrapped": type(dmp._dmp_wrapped_module).__name__,
        "embedding module": sharded,
    }


def single_process_reference(world_size: int, steps: int, lr: float) -> dict[str, torch.Tensor]:
    """What one process computes on the union of every rank's batch."""
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    for step in range(steps):
        parts = [_batch(step, r) for r in range(world_size)]
        # The mean over all samples equals the mean of the per-rank means
        # because every rank has the same batch size.
        loss = (
            sum(
                F.binary_cross_entropy_with_logits(model(x, kjt).squeeze(-1), y)
                for x, kjt, y in parts
            )
            / world_size
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {k: v.detach() for k, v in model.state_dict().items()}


@demo(
    "DistributedModelParallel on CPU processes (gloo)",
    slow=True,
    requires=("gloo",),
    fast={"steps": 2},
)
def dmp_training(
    world_size: int = 2, sharding_type: str = "table_wise", steps: int = 5, lr: float = 0.5
) -> dict[str, Any]:
    """Train a small DLRM on `world_size` processes and compare with one process.

    Each rank feeds its own batch. Embedding lookups travel to the rank that
    owns the table (all-to-all) and back; the dense layers are replicated and
    their gradients averaged by DDP. torchrec also divides the embedding
    gradients by the world size, so the run equals one process training on
    the union of the batches. On GPUs the same code uses NCCL and the
    GPU-only sharding types; that is described, not run, here.
    """
    if sharding_type not in ("table_wise", "column_wise", "table_column_wise", "data_parallel"):
        raise Unavailable(f"{sharding_type!r} sharding needs GPUs (compute device cuda).")
    losses: dict[int, list[float]] = {r: [] for r in range(world_size)}
    results: dict[int, Any] = {}
    for event in parallel.stream(dmp_worker, world_size, args=(sharding_type, steps, lr)):
        if event.final:
            results[event.rank] = event.value
        else:
            losses[event.rank].append(event.value["loss"])
    reference = single_process_reference(world_size, steps, lr)

    # Reassemble every table from the shards the ranks returned.
    errors, owners = {}, {}
    for key, expected in reference.items():
        if isinstance(results[0]["state"][key], list):
            merged = torch.full_like(expected, float("nan"))
            for rank in range(world_size):
                for (r0, c0), tensor in results[rank]["state"][key]:
                    merged[r0 : r0 + tensor.shape[0], c0 : c0 + tensor.shape[1]] = tensor
                    owners.setdefault(key.split(".")[-2], []).append(
                        {
                            "rank": rank,
                            "rows": f"{r0}..{r0 + tensor.shape[0]}",
                            "cols": f"{c0}..{c0 + tensor.shape[1]}",
                        }
                    )
        else:
            merged = results[0]["state"][key]
            if "embedding_bags" in key:
                # data_parallel: every rank holds the whole table.
                owners[key.split(".")[-2]] = [
                    {"rank": r, "rows": "all", "cols": "all"} for r in range(world_size)
                ]
        errors[key] = float((merged - expected).abs().max())
    return {
        "losses": losses,
        "owners": owners,
        "plan text": results[0]["plan"],
        "facts": {
            "max |sharded - single process| over all parameters": max(errors.values()),
            "matches one process (atol 1e-5)": max(errors.values()) < 1e-5,
            "DMP wraps the dense part in": results[0]["wrapped"],
            "sharded embedding module": results[0]["embedding module"],
            "processes": world_size,
            "backend": "gloo",
        },
    }


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


class _Lookup(torch.nn.Module):
    """A model whose only work is the embedding lookup, to keep the focus there."""

    def __init__(self, dim: int, rows: int) -> None:
        super().__init__()
        self.ebc = modules.EmbeddingBagCollection(
            tables=[
                configs.EmbeddingBagConfig(
                    name=f"t{i}", embedding_dim=dim, num_embeddings=rows, feature_names=[f"f{i}"]
                )
                for i in range(3)
            ]
        )

    def forward(self, features: Any) -> Any:
        return self.ebc(features)


QUANT_DTYPES = {"int8": "qint8", "int4": "quint4x2", "fp16": "float16"}


@demo("Quantized inference: quantize_inference_model and shard_quant_model")
def quantized_inference(
    dtype: str = "int8", dim: int = 64, rows: int = 1000, world_size: int = 2, seed: int = 0
) -> dict[str, Any]:
    """Shrink the tables for serving, then shard the quantized model.

    quantize_inference_model swaps every EmbeddingBagCollection for a
    quantized one backed by FBGEMM's inference kernels. Each int8 or int4 row
    is stored as [fp16 scale | fp16 bias | codes] padded to a multiple of 16
    bytes, and value = code * scale + bias; fp16 rows are just halves.

    shard_quant_model then places the tables on `world_size` devices (here
    CPU "devices" of one process: inference sharding needs no process group).
    On CPU both steps, and the sharded forward, need
    `set_propogate_device(True)` (spelled like that in torchrec); without it
    the kernels are created for CUDA. It is a global switch, so this demo
    restores it afterwards.
    """
    torch.manual_seed(seed)
    model = _Lookup(dim, rows)
    g = torch.Generator().manual_seed(seed)
    kjt = jagged.KeyedJaggedTensor.from_lengths_sync(
        keys=["f0", "f1", "f2"],
        values=torch.randint(0, rows, (24,), generator=g),
        lengths=torch.full((12,), 2, dtype=torch.int32),
    )
    with torch.no_grad():
        reference = model(kjt)
    # Without this switch the inference kernels are created for torch.cuda.
    before = global_settings.get_propogate_device()
    global_settings.set_propogate_device(True)
    # FBGEMM's inference kernels log through the root logger (which would
    # configure logging for the whole process) and shard_quant_model builds
    # its Topology directly (which logs a warning); both are muted here only.
    try:
        with quiet_torchrec_logs(_PLANNER_TYPES_LOG):
            quant = inference.quantize_inference_model(
                copy.deepcopy(model), quantization_dtype=getattr(torch, QUANT_DTYPES[dtype])
            )
            with torch.no_grad():
                quantized = quant(kjt)
            sharded, plan = inference.shard_quant_model(
                copy.deepcopy(quant),
                world_size=world_size,
                compute_device="cpu",
                sharding_device="cpu",
            )
            # Sharding builds new kernels, so the weights are loaded afterwards,
            # as a serving system would from a checkpoint. The quantized kernel
            # hands out each table as (codes, scale and bias); the sharded
            # module's state_dict names them weight, weight_qscale, weight_qbias.
            tables = quant.ebc.tbes[0].split_embedding_weights()
            weights = {}
            for i, (codes, qparams) in enumerate(tables):
                prefix = f"ebc.embedding_bags.t{i}.weight"
                weights[prefix] = codes
                if qparams is not None:
                    weights[prefix + "_qscale"] = qparams[:, 0:2].contiguous().view(torch.float16)
                    weights[prefix + "_qbias"] = qparams[:, 2:4].contiguous().view(torch.float16)
            if dtype != "int4":
                # The sharded int4 state_dict wraps codes in torchrec's packed
                # UInt4Tensor, which a plain uint8 tensor cannot be copied into.
                sharded.load_state_dict(weights, strict=False)
            # The switch is read again in forward, so the call stays inside.
            with torch.no_grad():
                sharded_out = sharded(kjt)
    finally:
        global_settings.set_propogate_device(before)
    codes, qparams = quant.ebc.tbes[0].split_embedding_weights()[0]
    row_bytes = codes.shape[1] + (qparams.shape[1] if qparams is not None else 0)
    align = quant.ebc.tbes[0].row_alignment
    stored = -(-row_bytes // align) * align
    facts: dict[str, Any] = {
        "module after quantization": f"{type(quant.ebc).__module__}.{type(quant.ebc).__name__}",
        "fp32 row (bytes)": dim * 4,
        "codes per row (bytes)": codes.shape[1],
        "scale + bias per row (bytes)": qparams.shape[1] if qparams is not None else 0,
        f"stored row, padded to {align} bytes": stored,
        "size vs fp32": round(stored / (dim * 4), 3),
        "max |quantized - float| over outputs": round(
            float((quantized.values() - reference.values()).abs().max()), 6
        ),
    }
    layout = {"fp16 scale": 2, "fp16 bias": 2} if qparams is not None else {}
    layout[f"{dtype} codes"] = codes.shape[1]
    layout["padding"] = stored - row_bytes
    if qparams is not None:
        # Decode one table by hand: value = code * scale + bias, per row.
        # int4 packs two codes per byte, low nibble first.
        if dtype == "int4":
            values = torch.stack([codes & 0xF, codes >> 4], dim=-1).flatten(1).float()
        else:
            values = codes.float()
        scale_bias = qparams[:, :4].contiguous().view(torch.float16).float()
        decoded = values * scale_bias[:, :1] + scale_bias[:, 1:]
        weight = model.ebc.embedding_bags["t0"].weight.detach()
        facts["decode code * scale + bias: max error"] = round(
            float((decoded - weight).abs().max()), 6
        )
    facts.update(
        {
            "sharded module": type(sharded.ebc).__name__,
            "plan": {k: (v.sharding_type, v.ranks) for k, v in plan.plan["ebc"].items()},
            "sharded output keys (grouped by rank)": sharded_out.keys(),
            "unsharded output keys": quantized.keys(),
            # KeyedTensor.keys() is a method returning a list, not dict keys.
            "sharded == quantized, per key": (
                all(torch.equal(sharded_out[k], quantized[k]) for k in quantized.keys())  # noqa: SIM118
                if dtype != "int4"
                else "not compared: int4 weights were not reloaded"
            ),
            "propagate-device switch restored": global_settings.get_propogate_device() == before,
        }
    )
    return {"layout": layout, "facts": facts}
