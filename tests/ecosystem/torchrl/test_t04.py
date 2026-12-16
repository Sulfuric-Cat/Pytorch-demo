"""Check that torchrl/04 shows what its comments claim about collectors."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("torchrl")

from torch_tour.ecosystem.torchrl import t04_collectors as topic


def test_batches_and_random_frames():
    out = topic.collector_basics(
        frames_per_batch=40, total_frames=200, init_random_frames=40, max_steps=15
    )
    batches = out["batches"]
    assert [b["frames so far"] for b in batches] == [40, 80, 120, 160, 200]
    assert batches[0]["share of random actions"] == 1.0
    assert all(b["share of random actions"] == 0.0 for b in batches[1:])
    ids = out["trajectory ids per step"]
    # 15-step episodes: the ids increase by one every 15 frames, across batches.
    assert ids.tolist() == [i // 15 for i in range(200)]
    assert out["is a BaseCollector"] is True


def test_total_frames_is_rounded_up():
    with pytest.warns(UserWarning, match="not exactly divisible"):
        out = topic.collector_basics(frames_per_batch=40, total_frames=50, init_random_frames=0)
    assert [b["shape"] for b in out["batches"]] == ["(40,)", "(40,)"]


def test_trajectory_views_agree():
    out = topic.trajectories(frames=48, max_steps=10)
    assert out["padded shape (legacy)"] == (5, 10)
    assert out["padded mask (True = real step)"].sum().item() == 48
    _starts, _stops, lengths = out["find_start_stop_traj: starts / stops / lengths"]
    assert lengths == [10, 10, 10, 10, 8]
    assert len(out["returns by traj id"]) == 5


def test_buffer_is_filled_by_the_collector():
    out = topic.collector_into_buffer(frames_per_batch=30, batches=3)
    assert out["what iteration yields"] == ["NoneType"] * 3
    assert out["buffer size after each batch"] == [30, 60, 90]
    assert out["hook calls"] == ["pre", "post (30,)"] * 3


def test_evaluator_reports_episode_metrics():
    out = topic.evaluator(trajectories=2, max_steps=12)
    for result in (out["evaluate(step=0)"], out["wait() result"]):
        assert result["eval/episode_length"] == 12.0
        assert result["eval/num_episodes"] == 2
    assert out["wait() result"]["eval/step"] == 1


def test_policy_output_is_its_bias():
    policy = topic.make_policy(bias=0.3)
    td = topic.make_point_mass().reset()
    torch.testing.assert_close(policy(td)["action"], torch.full((2,), 0.3))
