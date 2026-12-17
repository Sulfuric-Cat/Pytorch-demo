"""Check that core/43 shows what its comments claim.

Launching processes costs a second or more each time, so the process-based
checks share a few module-scoped launches instead of one per assertion.
"""

from __future__ import annotations

import sys

import pytest
import torch

from torch_tour import parallel
from torch_tour.core import t43_distributed as topic

pytestmark = pytest.mark.timeout(300)


@pytest.fixture(scope="module")
def collectives():
    return topic.collectives(world_size=3, length=3)


def _row(rows, key, label="call"):
    return next(row for row in rows if row[label] == key)


def test_backend_table_matches_this_build():
    rows = {row["backend"]: row["available"] for row in topic.backends()}
    assert rows["gloo"] is True
    assert rows["nccl"] is torch.distributed.is_nccl_available()
    assert rows["Backend('GLOO')"] is True


def test_collectives_move_data_as_described(collectives):
    ops = collectives["operations"]
    own = [torch.arange(3.0) + 10 * rank for rank in range(3)]
    everyone = torch.cat(own)
    # broadcast: the last rank's tensor everywhere.
    assert all(torch.equal(t, own[2]) for t in ops["broadcast"]["after"])
    # all_reduce: the sum everywhere; reduce: the sum on rank 0 only.
    assert all(torch.equal(t, sum(own)) for t in ops["all_reduce"]["after"])
    assert torch.equal(ops["reduce"]["after"][0], sum(own))
    assert ops["reduce"]["after"][1] is None
    # The three all_gather spellings agree, on every rank.
    for name in ("all_gather", "all_gather_into_tensor", "all_gather_single"):
        assert all(torch.equal(t, everyone) for t in ops[name]["after"])
    # gather: only the destination receives.
    assert torch.equal(ops["gather"]["after"][0], everyone)
    assert ops["gather"]["after"][1:] == [None, None]
    # scatter: rank r receives piece r of the source's list.
    for rank, received in enumerate(ops["scatter"]["after"]):
        assert torch.equal(received, own[0] + 100 * rank)


def test_reduce_scatter_and_all_to_all_run_on_gloo(collectives):
    ops = collectives["operations"]
    # chunk r of rank k is arange(2) + 10 r + k; rank r gets the sum over k.
    for rank, received in enumerate(ops["reduce_scatter"]["after"]):
        expected = sum(torch.arange(2.0) + 10 * rank + k for k in range(3))
        assert torch.equal(received, expected)
        assert torch.equal(ops["reduce_scatter_single"]["after"][rank], expected)
    # all_to_all: rank r ends with chunk r of every rank, in rank order.
    for rank, received in enumerate(ops["all_to_all"]["after"]):
        expected = torch.cat([torch.arange(2.0) + 10 * rank + k for k in range(3)])
        assert torch.equal(received, expected)
        assert torch.equal(ops["all_to_all_single"]["after"][rank], expected)


def test_gloo_lacks_gather_single_and_says_so(collectives):
    assert list(collectives["unsupported"]) == ["gather_single"]
    assert "gloo does not support" in collectives["unsupported"]["gather_single"]


def test_reduce_ops_agree_across_ranks_and_premul_sum_is_rejected():
    rows = {row["op"]: row for row in topic.reduce_ops(world_size=2)}
    assert all(row["identical on all ranks"] for row in rows.values())
    assert rows["SUM"]["result on every rank"] == "[6, 8, 10, 28]"
    assert rows["AVG"]["result on every rank"] == "[3.0, 4.0, 5.0, 14.0]"
    assert rows["BXOR"]["result on every rank"] == "[4, 4, 4, 28]"
    assert rows["PREMUL_SUM(0.5)"]["supported by gloo"] is False
    assert all(row["supported by gloo"] for name, row in rows.items() if "PREMUL" not in name)


def test_point_to_point_delivers_to_the_named_rank():
    rows = topic.point_to_point(world_size=3)
    ring = _row(rows, "isend/irecv ring: received", "experiment")
    # Each rank receives its left neighbour's rank number.
    assert ring["rank 0"].startswith("[2.0, 2.0]")
    assert ring["rank 1"].startswith("[0.0, 0.0]")
    assert ring["rank 2"].startswith("[1.0, 1.0]")
    assert _row(rows, "send / recv (tag=7)", "experiment")["rank 1"].endswith("from rank 0")
    assert _row(rows, "handle type", "experiment")["rank 0"] == "Work"
    # gloo cannot send to the sending rank itself: an error on Linux; on
    # Windows the worker crashed with an access violation (0xC0000005).
    to_self = _row(rows, "isend(dst=own rank), alone in a 1-rank job", "experiment")["rank 0"]
    if sys.platform == "win32":
        assert to_self != "worked"
    else:
        assert "RuntimeError" in to_self


def test_group_of_first_and_last_rank():
    rows = topic.groups(world_size=4)
    assert _row(rows, "get_process_group_ranks(group)")["rank 2"] == [0, 3]
    ranks = _row(rows, "get_rank(group)")
    assert [ranks[f"rank {r}"] for r in range(4)] == [0, -1, -1, 1]
    assert _row(rows, "new_group returns")["rank 1"] == "-100"
    reduced = _row(rows, "x after all_reduce(group=group)")
    # Members hold 1 + 4; non-members keep their own value.
    assert reduced["rank 0"] == [5.0, 5.0] and reduced["rank 3"] == [5.0, 5.0]
    assert reduced["rank 1"] == [2.0, 2.0]
    assert _row(rows, "split_group(evens, odds): my group")["rank 3"] == [1, 3]


def test_object_collectives():
    rows = topic.object_collectives(world_size=2)
    broadcast = _row(rows, "broadcast_object_list")
    assert broadcast["rank 0"] == broadcast["rank 1"] == "[{'lr': 0.1}, 'adam', 3]"
    assert _row(rows, "gather_object")["rank 1"] == "None"
    assert _row(rows, "scatter_object_list")["rank 1"] == "['shard for rank 1']"


def test_stores_agree_except_where_the_demo_says():
    rows = {row["operation"]: row for row in topic.key_value_stores()}
    names = (
        ("FileStore", "TCPStore")
        if sys.platform == "win32"
        else ("HashStore", "FileStore", "TCPStore")
    )
    for name in names:
        assert rows['add("n", 5); add("n", 2)'][name] == "(5, 7)"
        # A failed compare_set leaves and returns the old value.
        assert rows['compare_set("k", "other", "v2")'][name] == "b'v1'"
        assert rows['compare_set("k", "v1", "v2")'][name] == "b'v2'"
    assert "DistStoreError" in rows['wait(["missing"], 50 ms)']["TCPStore"]
    assert rows['delete_key("k") twice']["TCPStore"] == "(True, False)"
    assert rows['PrefixStore("job1", store).set("x") is stored as']["TCPStore"] == "['job1/x']"


def test_monitored_barrier_names_the_rank_that_did_not_arrive():
    rows = topic.monitored_barrier_report(world_size=2, seconds=0.5)
    assert (
        "Rank" in rows[0]["outcome"] and "1 failed to pass monitoredBarrier" in rows[0]["outcome"]
    )


@pytest.mark.parametrize(("level", "caught"), [("OFF", False), ("DETAIL", True)])
def test_detail_level_catches_a_shape_mismatch(level, caught):
    out = topic.debug_levels(level=level)
    row = _row(out["ranks"], "all_reduce with mismatched shapes")
    assert ("Detected mismatch between collectives" in row["rank 0"]) is caught
    assert ("Detected mismatch between collectives" in row["rank 1"]) is caught
    if not caught:
        # Without the check rank 0 returns a number that looks fine and is wrong.
        assert row["rank 0"].startswith("no error")


def test_distributed_mean_matches_single_process_with_uneven_shards():
    out = topic.distributed_mean(world_size=3, n=1000)
    assert out["shard sizes"] == [334, 333, 333]
    assert out["equal"] and out["all ranks agree"]
    wrong = out["mean of local means (wrong when shards differ in size)"]
    assert wrong != out["single-process mean"]


def test_launcher_reports_worker_errors_instead_of_hanging():
    with pytest.raises(parallel.WorkerError) as info:
        parallel.launch(topic.shard_mean_worker, 2, ("not a number", 0), timeout=60)
    assert set(info.value.failures) == {0, 1}
    assert "TypeError" in info.value.failures[0]
