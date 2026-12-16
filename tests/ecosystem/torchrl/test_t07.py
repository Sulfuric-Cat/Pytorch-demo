"""Check that torchrl/07 shows what its comments claim about PPO."""

from __future__ import annotations

import math

import pytest
import torch

pytest.importorskip("torchrl")

from torch_tour.ecosystem.torchrl import t07_ppo as topic


def test_components_contract():
    out = topic.ppo_components()
    assert "action_log_prob" in out["collected batch keys"]
    assert {"advantage", "value_target", "state_value"} <= set(out["GAE adds"])
    mean, std = out["advantage mean / std (average_gae normalizes)"]
    assert abs(mean) < 1e-5 and std == pytest.approx(1.0, abs=1e-4)
    assert {"loss_objective", "loss_critic", "loss_entropy", "clip_fraction"} <= set(
        out["ClipPPOLoss returns"]
    )


def test_pendulum_observation_is_sin_cos_speed():
    env = topic.make_env("pendulum")
    td = env.reset()
    sin, cos, speed = td["observation"].tolist()
    assert sin == pytest.approx(math.sin(td["th"].item()), abs=1e-6)
    assert cos == pytest.approx(math.cos(td["th"].item()), abs=1e-6)
    assert speed == pytest.approx(td["thdot"].item(), abs=1e-6)


def test_ppo_improves_on_the_point_mass_and_restores_threads():
    threads = torch.get_num_threads()
    records = list(
        topic.train_ppo(total_frames=6000, frames_per_batch=1000, epochs=6, eval_every=3)
    )
    assert torch.get_num_threads() == threads
    assert [r.frames for r in records] == [1000 * i for i in range(1, 7)]
    assert records[-1].episode_return > records[0].episode_return
    assert all(r.clip_fraction >= 0 for r in records)
    # Evaluation every third iteration and at the end.
    assert [r.iteration for r in records if r.eval_return == r.eval_return] == [3, 6]
    assert records[2].eval_path.shape == (50, 2)


def test_training_logs_to_tensorboard(tmp_path):
    from torch_tour import tb

    writer = tb.make_writer("torchrl/07", run="test", root=tmp_path)
    list(topic.train_ppo(total_frames=500, frames_per_batch=250, epochs=1, writer=writer))
    writer.close()
    files = list((tmp_path / "torchrl-07" / "test").glob("events.out.tfevents.*"))
    assert files
