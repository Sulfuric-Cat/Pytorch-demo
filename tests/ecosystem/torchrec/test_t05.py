"""Check that torchrec/05 shows what its comments claim about sharding and inference."""

from __future__ import annotations

import pytest

pytest.importorskip("torchrec")

from torch_tour.ecosystem.torchrec import t05_distributed as topic
from torch_tour.env import Unavailable, missing


def test_cpu_plan_places_whole_tables():
    out = topic.sharding_plan(world_size=4, compute_device="cpu")
    facts = out["facts"]
    assert facts["sharding types offered on cpu"] == [
        "data_parallel",
        "table_wise",
        "column_wise",
        "table_column_wise",
    ]
    assert facts["isinstance(plan, ShardingPlan)"] is True
    tables = {row["table"] for row in out["shards"]}
    assert tables == {f"t{i}" for i in range(5)}
    # Every table is on exactly one rank, and every rank holds something.
    assert len(out["shards"]) == 5
    assert {row["rank"] for row in out["shards"]} == {0, 1, 2, 3}


def test_gpu_plan_splits_the_big_table_by_rows():
    out = topic.sharding_plan(world_size=4, compute_device="cuda")
    t0 = [row for row in out["shards"] if row["table"] == "t0"]
    assert {row["sharding type"] for row in t0} == {"row_wise"}
    assert sorted(row["rank"] for row in t0) == [0, 1, 2, 3]
    assert sum(row["shard_sizes"][0] for row in t0) == topic.TABLE_ROWS[0]


def test_forcing_a_gpu_only_type_on_cpu_is_unavailable():
    with pytest.raises(Unavailable, match="row_wise"):
        topic.sharding_plan(compute_device="cpu", force="row_wise")
    forced = topic.sharding_plan(world_size=2, force="column_wise")
    assert forced["facts"]["sharding types chosen"] == ["column_wise"]


def test_heuristical_reservation_reserves_hbm():
    facts = topic.sharding_plan(compute_device="cuda", reservation="heuristical")["facts"]
    assert facts["reserved per device (heuristical, GiB)"] < 16.0


def test_planner_pipeline():
    out = topic.planner_pipeline(compute_device="cuda", world_size=4, table="t0", proposals=3)
    kernels = {(o["sharding type"], o["kernel"]) for o in out["options"]}
    assert ("row_wise", "fused") in kernels and ("table_wise", "fused_uvm_caching") in kernels
    assert len(out["proposals"]) == 3
    facts = out["facts"]
    assert facts["after reserving 15% (GiB)"] == pytest.approx(0.85 * 16.0, abs=0.01)
    cpu = topic.planner_pipeline(compute_device="cpu", proposals=1)["facts"]
    # The percentage reservation only shrinks HBM, which a CPU topology does not use.
    assert cpu["after reserving 15% (GiB)"] == cpu["device memory before reservation (GiB)"]


def test_quantized_row_layout_and_sharded_inference():
    import logging

    handlers = list(logging.getLogger().handlers)
    out = topic.quantized_inference(dtype="int8", dim=64, world_size=2)
    # FBGEMM logs through the root logger; the demo keeps that from configuring it.
    assert logging.getLogger().handlers == handlers
    facts = out["facts"]
    assert out["layout"] == {"fp16 scale": 2, "fp16 bias": 2, "int8 codes": 64, "padding": 12}
    assert facts["stored row, padded to 16 bytes"] == 80
    assert facts["decode code * scale + bias: max error"] < 1e-3
    assert facts["sharded == quantized, per key"] is True
    assert facts["propagate-device switch restored"] is True
    assert sorted(facts["sharded output keys (grouped by rank)"]) == ["f0", "f1", "f2"]
    int4 = topic.quantized_inference(dtype="int4", dim=64)
    assert int4["facts"]["stored row, padded to 16 bytes"] == 48
    # Half a quantization step of a 4-bit code over the init range +-sqrt(1/1000).
    assert int4["facts"]["decode code * scale + bias: max error"] < 0.0025
    fp16 = topic.quantized_inference(dtype="fp16", dim=64)["facts"]
    assert fp16["stored row, padded to 16 bytes"] == 128
    assert fp16["sharded == quantized, per key"] is True


@pytest.mark.skipif(missing("gloo") is not None, reason="needs the gloo backend")
def test_two_processes_match_one():
    out = topic.dmp_training(world_size=2, sharding_type="column_wise", steps=2)
    facts = out["facts"]
    assert facts["matches one process (atol 1e-5)"] is True
    assert facts["DMP wraps the dense part in"] == "DistributedDataParallel"
    assert facts["sharded embedding module"].endswith("ShardedEmbeddingBagCollection: True)")
    assert [len(v) for v in out["losses"].values()] == [2, 2]
    # Column-wise: each table's 16 columns are split over both ranks.
    assert sorted(o["cols"] for o in out["owners"]["t0"]) == ["0..8", "8..16"]
