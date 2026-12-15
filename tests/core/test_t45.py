"""Check that core/45 shows what its comments claim.

Every demo launches processes, so each test makes one launch and checks
several claims. A demo may raise Unavailable on a machine that cannot form a
gloo group; then the claim cannot be checked there and the test is skipped.
"""

from __future__ import annotations

import pytest
import torch

from torch_tour.core import t45_dtensor_fsdp as topic
from torch_tour.env import Unavailable

pytestmark = pytest.mark.timeout(600)


def run(fn, **kwargs):
    try:
        result = fn(**kwargs)
        return list(result) if fn.__demo__.streaming else result
    except Unavailable as err:
        pytest.skip(f"unavailable here: {err}")


def test_mesh_rows_are_tp_groups_and_columns_dp_groups():
    out = run(topic.device_mesh_layout, dp=2, tp=2)
    assert out["mesh"] == [[0, 1], [2, 3]] and out["names"] == ("dp", "tp")
    assert out["size, size(0), size(1)"] == (4, 2, 2)
    by_rank = {r["rank"]: r for r in out["ranks"]}
    assert by_rank[3]["coordinate (dp, tp)"] == (1, 1)
    assert by_rank[2]["ranks in my tp group"] == [2, 3]
    assert by_rank[2]["ranks in my dp group"] == [0, 2]
    # all_reduce over the row adds 2 + 3.
    assert by_rank[2]["sum of ranks over tp"] == 5.0
    assert by_rank[2]["mesh['tp'].mesh"] == [2, 3]
    assert out["from_group(WORLD).mesh"] == [0, 1, 2, 3]


def test_placements_split_like_chunk_and_redistribute_uses_the_named_collectives():
    out = run(topic.dtensor_placements, world_size=2, rows=5, cols=4)
    places = out["placements"]
    # Uneven: 5 rows over 2 ranks is 3 + 2, as torch.chunk splits.
    assert places["Shard(0)"]["local shapes"] == [(3, 4), (2, 4)]
    assert places["Shard(1)"]["local shapes"] == [(5, 2), (5, 2)]
    assert places["Replicate()"]["local shapes"] == [(5, 4), (5, 4)]
    assert torch.equal(places["Shard(0)"]["local"][1], out["global"][3:])
    assert (places["Shard(0)"]["owner"][:3] == 0).all() and (
        places["Shard(0)"]["owner"][3:] == 1
    ).all()
    # The Partial summands add up to the global matrix.
    assert torch.equal(sum(places["Partial()"]["local"]), out["global"])
    assert all(out["full_tensor() correct"].values())
    moves = {(r["from"], r["to"]): r for r in out["redistribute"]}
    assert moves[("Shard(0)", "Replicate()")]["collectives"] == {"all_gather_into_tensor": 1}
    assert moves[("Partial()", "Replicate()")]["collectives"] == {"all_reduce": 1}
    assert moves[("Partial()", "Shard(0)")]["collectives"] == {"reduce_scatter_tensor": 1}
    assert moves[("Replicate()", "Shard(1)")]["collectives"] == "none (local slicing)"
    assert all(r["same logical tensor"] for r in out["redistribute"])
    assert "Shard to Partial" in out["Replicate() -> Partial()"]
    # Rank 1 passed ones, rank 0 zeros: rank 0's data is what gets distributed.
    assert torch.equal(out["distribute_tensor of rank-specific data"], torch.zeros(2, 2))


def test_dtensor_math_matches_one_process_and_random_factories_need_an_accelerator_mesh():
    out = run(topic.dtensor_ops, world_size=2)
    assert out["(a @ w) placements"] == "(Shard(dim=0),)"
    assert out["sum() placements"] == "(Partial(sum),)"
    assert out["w.grad placements"] == "(Partial(sum),)"
    assert abs(out["loss (DTensor)"] - out["loss (one process)"]) < 1e-5
    assert out["max |grad w - reference|"] < 1e-5 and out["max |grad a - reference|"] < 1e-6
    assert "mixed torch.Tensor and DTensor" in out["DTensor + torch.Tensor"]
    assert out["... inside implicit_replication()"] == "(Shard(dim=0),)"
    # Rank 1 holds elements 4..7 and adds its rank.
    assert out["local_map(x * 10 + rank) on arange(8)"] == [0, 10, 20, 30, 41, 51, 61, 71]
    factories = {row["call"]: row for row in out["factories (rank 0)"]}
    assert factories["dt.ones(4, 3)"]["local shape"] == (2, 3)
    assert factories["dt.full((4, 3), 7.0)"]["local values"] == [[7.0] * 3] * 2
    assert factories["dt.logspace(0, 3, 4)"]["local values"] == [1.0, 10.0]
    for name in ("dt.rand(4, 3)", "dt.randn(4, 3)"):
        assert factories[name]["outcome"] == "ran" or "unavailable" in factories[name]["outcome"]


def test_distribute_module_shards_the_weight_and_keeps_the_output():
    rows = run(topic.distribute_module_demo, world_size=2)
    assert [r["local weight shape"] for r in rows] == [(3, 4), (3, 4)]
    assert all(r["type(weight)"] == "DTensor" and r["output type"] == "Tensor" for r in rows)
    assert all(r["max |output - reference|"] < 1e-6 for r in rows)


def test_every_tensor_parallel_plan_reproduces_the_plain_model():
    out = run(topic.tensor_parallel, world_size=2)
    checks = {row["plan"]: row for row in out["checks"]}
    assert all(row["max |output - single process|"] < 1e-5 for row in out["checks"])
    megatron = checks["0: ColwiseParallel, 2: RowwiseParallel"]
    assert megatron["collectives"] == {"all_reduce": 1}
    assert megatron["max |grad - single process|"] < 1e-6
    sequence = next(row for plan, row in checks.items() if plan.startswith("norm: Sequence"))
    assert sequence["collectives"] == {"all_gather_into_tensor": 1, "reduce_scatter_tensor": 1}
    parameters = {p["parameter"]: p for p in out["parameters (rank 0)"]}
    # Colwise splits the weight's rows (output features), Rowwise its columns.
    assert parameters["0.weight"]["local shape"] == (4, 4)
    assert parameters["2.weight"]["local shape"] == (4, 4)
    assert parameters["0.weight"]["placements"] == "(Shard(dim=0),)"
    assert parameters["2.weight"]["placements"] == "(Shard(dim=1),)"
    assert parameters["2.bias"]["placements"] == "(Replicate(),)"


def test_fsdp2_training_matches_one_process_with_dim0_shards():
    records = run(topic.fsdp2_training, world_size=2, steps=4)
    summary = records[-1]
    assert summary["kind"] == "summary"
    assert len([r for r in records if r["kind"] == "step"]) == 8
    assert summary["max parameter difference to single process"] < 1e-5
    shards = {row["parameter"]: row for row in summary["shards"]}
    assert shards["4.weight"]["global shape"] == (3, 16)
    assert shards["4.weight"]["rank 0 shape"] == (2, 16)
    assert shards["4.weight"]["rank 1 shape"] == (1, 16)
    assert summary["parameter elements per rank"] == [210, 193]


def test_fsdp2_unshards_only_when_asked_and_accumulates_without_sync():
    out = run(topic.fsdp2_lifecycle, world_size=2)
    states = {row["moment"]: row for row in out["states"]}
    assert states["after fully_shard"]["layer 0"] == "DTensor (6, 4)"
    assert states["after model[2].unshard()"]["layer 2"] == "Parameter (6, 6)"
    assert states["after model[2].unshard()"]["layer 0"] == "DTensor (6, 4)"
    assert states["after model[0].unshard(async_op=True).wait()"]["layer 0"] == "Parameter (6, 4)"
    assert states["after forward"]["layer 0"] == "DTensor (6, 4)"
    assert out["isinstance(model[0], FSDPModule)"]
    assert out["model[0].weight.grad after a backward without sync"] == "None"
    assert out["max |accumulated grad - one big batch|"] < 1e-5
    assert out["after forward with reshard_after_forward=False"] == "Parameter"
    assert out["... and after backward (reshard_after_backward=True)"] == "DTensor"
    assert "mixed torch.Tensor and DTensor" in out["predict() before registering"]
    assert len(out["predict() after register_fsdp_forward_method"]) == 4


def test_fsdp2_policies_report_dtypes_and_the_pinned_memory_requirement():
    rows = {row["policy"]: row for row in run(topic.fsdp2_policies, world_size=2)}
    bf16 = rows["MixedPrecisionPolicy(param_dtype=bfloat16)"]
    assert bf16["output dtype"] == "bfloat16" and bf16["sharded parameter dtype"] == "float32"
    assert bf16["gradient dtype"] == "float32"
    assert 0 < bf16["max |output - float32 model|"] < 0.05
    assert rows["... + output_dtype=float32"]["output dtype"] == "float32"
    assert rows["default (no policy)"]["max |output - float32 model|"] == 0.0
    assert rows["CPUOffloadPolicy(pin_memory=False)"]["parameter device"] == "cpu"
    pinned = rows["CPUOffloadPolicy() (pin_memory=True)"]
    if torch.accelerator.is_available():
        assert "error" not in pinned
    else:
        assert "accelerator" in pinned["error"]


def test_fsdp2_state_dicts_are_sharded_and_full_only_on_rank0():
    rows = run(topic.fsdp2_state_dict, world_size=2)
    assert rows[0]["model.state_dict()"]["2.weight"] == "DTensor local (2, 6)"
    assert rows[1]["model.state_dict()"]["2.weight"] == "DTensor local (1, 6)"
    assert rows[0]["optimizer state of 0.weight"]["exp_avg"] == "DTensor"
    assert rows[0]["full state dict on this rank"]["0.weight"] == (6, 4)
    assert rows[1]["full state dict on this rank"] == {}
    assert all(r["restored model equals the original"] for r in rows)
