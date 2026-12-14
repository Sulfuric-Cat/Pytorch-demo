"""Check that core/44 shows what its comments claim.

Every process launch costs seconds, so each claim gets one launch and several
assertions rather than one launch per assertion.
"""

from __future__ import annotations

import pytest
import torch

from torch_tour.core import t44_ddp as topic

pytestmark = pytest.mark.timeout(600)


def test_sampler_pads_so_that_all_ranks_get_the_same_number_of_samples():
    out = topic.sampler_shards(world_size=2, dataset_size=9, shuffle=False)
    # 9 samples, 2 ranks: 5 each, so one index is drawn twice.
    assert out["samples per rank"] == 5
    assert out["epochs"][0] == [[0, 2, 4, 6, 8], [1, 3, 5, 7, 0]]
    assert out["repeated in epoch 0"] == [0] and out["never drawn in epoch 0"] == []


def test_sampler_drop_last_drops_instead_of_repeating():
    out = topic.sampler_shards(world_size=2, dataset_size=9, shuffle=False, drop_last=True)
    assert out["samples per rank"] == 4
    assert out["repeated in epoch 0"] == [] and out["never drawn in epoch 0"] == [8]


def test_sampler_needs_set_epoch_to_reshuffle():
    assert topic.sampler_shards(call_set_epoch=True)["epoch 1 differs from epoch 0"] is True
    assert topic.sampler_shards(call_set_epoch=False)["epoch 1 differs from epoch 0"] is False


def test_ddp_matches_single_process_training():
    records = list(topic.ddp_training(world_size=2, steps=6))
    steps = [r for r in records if r["kind"] == "step"]
    summary = records[-1]
    assert summary["kind"] == "summary"
    assert len(steps) == 12 and {r["rank"] for r in steps} == {0, 1}
    assert summary["max parameter difference between ranks"] == 0.0
    assert summary["max parameter difference to single process"] < 1e-5
    assert summary["max loss difference to single process"] < 1e-5


def test_ddp_gradient_is_the_mean_and_wrapping_copies_rank0():
    out = topic.gradient_averaging(world_size=2)
    before, after = out["parameters before wrapping"], out["parameters after wrapping"]
    assert not torch.equal(before[0], before[1])
    assert torch.equal(after[0], before[0]) and torch.equal(after[1], before[0])
    assert not torch.equal(out["local gradient"][0], out["local gradient"][1])
    assert out["max |DDP gradient - mean|"] < 1e-6


def test_sync_batchnorm_converts_and_reports_the_real_behaviour():
    rows = topic.sync_batchnorm(world_size=2)
    assert all(row["BatchNorm1d became"] == "SyncBatchNorm" for row in rows)
    outcome = rows[0]["DistributedDataParallel(model)"]
    if rows[0]["device"] == "cpu":
        assert "only work with GPU" in outcome
        assert "expected input tensor to be on GPU" in rows[0]["forward without DDP"]
    else:
        assert outcome == "works"


def test_no_sync_keeps_gradients_local_until_the_next_backward():
    out = topic.no_sync_accumulation(world_size=2)
    assert out["ranks agree inside no_sync"] is False
    assert out["ranks agree after the next backward"] is True


def test_unused_parameters_fail_by_default_and_both_flags_fix_it():
    rows = {row["setting"]: row["rank 0"] for row in topic.unused_parameters(world_size=2)}
    assert rows["default"].startswith("failed in iteration 2")
    assert rows["find_unused_parameters=True"] == "3 iterations ran"
    assert rows["static_graph=True"] == "3 iterations ran"


def test_checkpoint_is_written_once_and_loads_everywhere():
    rows = topic.rank0_checkpoint(world_size=2)
    assert [row["wrote the file"] for row in rows] == [True, False]
    assert all(row["restored == own weights"] for row in rows)
    assert rows[0]["keys of ddp.state_dict()"][0].startswith("module.")
    assert not rows[0]["keys of ddp.module.state_dict()"][0].startswith("module.")


def test_comm_hooks_trade_bytes_for_accuracy():
    out = topic.comm_hooks(world_size=2, approximation_rank=1)
    rows = {row["hook"]: row for row in out["hooks"]}
    full = rows["allreduce_hook"]
    assert full["relative error vs exact mean"] < 1e-6 and full["ranks agree"]
    assert full["payload bytes per backward"] == out["gradient elements"] * 4
    half = rows["fp16_compress_hook"]
    assert half["payload bytes per backward"] * 2 == full["payload bytes per backward"]
    assert 0 < half["relative error vs exact mean"] < 1e-2
    low_rank = rows["powerSGD_hook"]
    assert low_rank["payload bytes per backward"] < full["payload bytes per backward"] / 2
    assert low_rank["relative error vs exact mean"] > half["relative error vs exact mean"]
    assert low_rank["ranks agree"]
    # No communication at all: every rank keeps its own gradient.
    assert rows["noop_hook"]["ranks agree"] is False
    # bf16 needs NCCL or XCCL; on other machines the hook says so.
    assert (
        rows["bf16_compress_hook"]["outcome"] == "ran"
        or "BF16" in rows["bf16_compress_hook"]["outcome"]
    )
    assert out["first bucket seen by the custom hook"][0]["elements"] == out["gradient elements"]


def test_join_lets_ranks_finish_at_different_times():
    out = topic.join_uneven_inputs(world_size=2, base_batches=2)
    ranks = out["ranks"]
    assert [r["batches run inside Join"] for r in ranks] == [2, 4]
    assert out["parameters identical on all ranks"]
    # The custom Joinable counts all batches of all ranks, on every rank.
    assert [r["batches counted over all ranks"] for r in ranks] == [6, 6]
    assert [r["was the last rank to join"] for r in ranks] == [False, True]
    assert "exhausted" in ranks[0]["throw_on_early_termination=True"]
    assert "exhausted" in ranks[1]["throw_on_early_termination=True"]


def test_zero_shards_optimizer_state_without_changing_the_result():
    out = topic.zero_redundancy_optimizer(world_size=2, steps=3)
    assert out["parameters identical on all ranks"]
    assert out["max difference to plain Adam"] < 1e-6
    ranks = out["ranks"]
    full = ranks[0]["Adam state elements without"]
    assert sum(r["Adam state elements with ZeRO"] for r in ranks) == full
    assert all(0 < r["Adam state elements with ZeRO"] < full for r in ranks)
    assert ranks[0]["state_dict() before consolidating"].startswith("RuntimeError")
    assert ranks[0]["state entries after consolidate_state_dict(to=0)"] == 4


def test_post_local_sgd_drifts_between_averaging_steps():
    out = topic.post_local_sgd(world_size=2, steps=8, warmup_steps=4, period=2)
    drift = out["max parameter difference between ranks"]
    # Identical through the warm-up and at every averaging step after it.
    assert out["steps where the ranks agree"] == [1, 2, 3, 4, 5, 7]
    assert drift[5] > 0 and drift[7] > 0


def test_torchrun_sets_the_documented_environment():
    out = topic.torchrun_launch(nproc=2)
    workers = out["workers"]
    assert [w["RANK"] for w in workers] == ["0", "1"]
    assert all(w["WORLD_SIZE"] == "2" and w["LOCAL_WORLD_SIZE"] == "2" for w in workers)
    assert all(w["all_reduce(rank + 1)"] == 3.0 for w in workers)
    assert all(w["is_torchelastic_launched()"] for w in workers)
    assert workers[0]["MASTER_PORT"] == workers[1]["MASTER_PORT"]
    assert "TORCHELASTIC_RESTART_COUNT" in out["all TORCHELASTIC_* variables"]
    assert out["attempts that completed"] == ["0"]


def test_torchrun_options_are_parsed_without_side_effects(monkeypatch):
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    out = topic.torchrun_options("--nnodes=1:4 --nproc-per-node=2 --max-restarts=3")
    assert out["min_nodes : max_nodes"] == "1 : 4"
    assert out["max_restarts"] == 3 and out["nproc_per_node"] == 2
    assert out["arguments passed to the script"][-3:] == ["train.py", "--lr", "0.1"]
    import os

    assert "OMP_NUM_THREADS" not in os.environ
