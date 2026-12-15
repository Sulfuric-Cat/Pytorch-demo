"""Check that core/46 shows what its comments claim.

Process launches cost seconds, so each test launches once and checks several
claims. Unavailable (no gloo group possible here) skips the test.
"""

from __future__ import annotations

import pytest
import torch

from torch_tour.core import t46_pipelining_dcp as topic
from torch_tour.env import Unavailable

pytestmark = pytest.mark.timeout(600)


def run(fn, **kwargs):
    try:
        return fn(**kwargs)
    except Unavailable as err:
        pytest.skip(f"unavailable here: {err}")


def test_microbatches_differ_by_at_most_one_and_merge_back():
    out = topic.microbatches(batch=10, chunks=4)
    assert out["microbatch shapes"] == [(3, 2), (3, 2), (2, 2), (2, 2)]
    assert out["merge_chunks(x * 10) == x * 10"]
    assert topic.microbatches(batch=8, chunks=4)["mask of microbatch 0"] == [True, False]


def test_timeline_respects_dependencies():
    # Two stages, one microbatch: the forward on stage 1 waits for stage 0,
    # the backward on stage 0 waits for stage 1's backward.
    slots = topic.timeline({0: [("F", 0, 0), ("B", 0, 0)], 1: [("F", 1, 0), ("B", 1, 0)]}, 2)
    kinds = {r: [a and (a["kind"], a["stage"]) for a in row] for r, row in slots.items()}
    assert kinds == {0: [("F", 0), None, None, ("B", 0)], 1: [None, ("F", 1), ("B", 1)]}


@pytest.mark.parametrize("schedule", ["1F1B", "Interleaved1F1B", "ZBVZeroBubble"])
def test_schedules_reproduce_the_unsplit_model(schedule):
    out = run(topic.pipeline_schedules, schedule=schedule, world_size=2, n_microbatches=4)
    assert out["max |output - single process|"] < 1e-5
    assert out["max |grad - single process|"] < 1e-5
    assert len(out["microbatch losses"]) == 4
    assert abs(out["mean of microbatch losses"] - out["single-process loss"]) < 1e-5
    actions = [a for row in out["timeline"].values() for a in row if a is not None]
    stages = 2 if schedule == "1F1B" else 4
    # Every stage runs a forward for every microbatch, exactly once.
    forwards = sorted((a["stage"], a["microbatch"]) for a in actions if a["kind"] == "F")
    assert forwards == [(s, m) for s in range(stages) for m in range(4)]
    if schedule == "1F1B":
        assert out["stages per rank"] == {0: [0], 1: [1]}
        # 1F1B: rank 0 starts the first backward before its last forward.
        row = [a["kind"] + str(a["microbatch"]) for a in out["timeline"][0] if a]
        assert row.index("B0") < row.index("F3")
        assert out["activation slots needed per rank"] == [None, None]
    else:
        assert all(n is not None and n > 0 for n in out["activation slots needed per rank"])
    if schedule == "ZBVZeroBubble":
        # V shape: rank 0 holds the first and the last stage.
        assert out["stages per rank"] == {0: [0, 3], 1: [1, 2]}
        assert {a["kind"] for a in actions} >= {"F", "I", "W"}


def test_gpipe_runs_all_forwards_before_any_backward():
    out = run(topic.pipeline_schedules, schedule="GPipe", world_size=2, n_microbatches=3)
    row = [a["kind"] for a in out["timeline"][0] if a]
    assert row == ["F", "F", "F", "B", "B", "B"]


def test_tracer_splits_where_asked_and_matches_the_unsplit_model():
    out = run(topic.tracer_frontend, n_microbatches=4)
    assert out["pipe_split: stages"] == 2
    assert out["pipe_split: rank 0 parameters"] == ["a.weight", "a.bias"]
    assert out["pipe_split: rank 1 parameters"][0] == "b.weight"
    assert out["SplitPoint: rank 1 parameters"][0].startswith("2.")
    assert out["pipe_split: max |output - unsplit|"] < 1e-5
    assert out["SplitPoint: max |output - unsplit|"] < 1e-5


def test_dcp_writes_shards_once_and_reshards_on_load():
    out = run(topic.dcp_save_load, world_size=2)
    names = [f["file"] for f in out["files"]]
    assert names == [".metadata", "__0_0.distcp", "__1_0.distcp"]
    metadata = {m["key"]: m for m in out["metadata"]}
    assert metadata["weight"]["chunks (offsets, sizes)"] == [((0, 0), (3, 4)), ((3, 0), (3, 4))]
    assert metadata["step"]["kind"] == "BytesStorageMetadata"
    # Each replicated key appears in exactly one rank's final plan.
    written = out["global plan (keys each rank writes)"]
    assert sum(keys.count("bias") for keys in written) == 1
    assert sum(keys.count("weight") for keys in written) == 2
    matrix = torch.arange(24.0).reshape(6, 4)
    assert torch.equal(out["loaded as Shard(1), per rank"][1], matrix[:, 2:])
    assert out["loaded step, config"] == (7, {"lr": 0.1})
    rows = out["rows per rank when loaded by 3 ranks"]
    assert torch.equal(torch.cat(rows), matrix)
    reads = [r for r in out["read items of the 3 ranks"] if r["rank"] == 1]
    assert len(reads) == 2  # rows 2 and 3 come from two different stored chunks
    assert out["single process: weight equals the saved matrix"]
    assert out["single process: rank_value (only one rank's copy was saved)"] in (0.0, 1.0)
    assert out["dcp_to_torch_save keys"] == ["bias", "config", "rank_value", "step", "weight"]


def test_async_save_keeps_the_state_of_the_moment_it_was_called():
    rows = run(topic.dcp_async, world_size=2)
    for row in rows:
        assert row["async_save returned"] == "Future"
        assert row["restored = state at async_save call"]
        assert row["state after the overlapped step differed"]
        assert row["Adam step restored"] == 1
        assert row["files with single_file_per_rank=False"][0] == ".metadata"
        assert len(row["files with single_file_per_rank=False"]) == 5
        fsspec = row["FsspecWriter/FsspecReader round trip"]
        assert fsspec is True or fsspec.startswith("skipped")
