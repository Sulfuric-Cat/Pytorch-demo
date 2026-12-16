"""Check that torchrl/09 shows what its comments claim about trainers, logging and checkpoints."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

pytest.importorskip("torchrl")

from torch_tour.ecosystem.torchrl import t09_trainers_logging as topic


def test_trainer_runs_its_hooks_and_logs_to_csv():
    out = topic.trainer_with_hooks(total_frames=1500, optim_steps_per_batch=10)
    scalars = out["logged scalars"]
    assert {"loss", "n_frames", "optim_steps", "r_evaluation"} <= set(scalars)
    # 15 batches of 100 frames: the custom op ran once per batch.
    assert len(out["epsilon after each batch"]) == 15
    eps = out["epsilon after each batch"]
    assert eps == sorted(eps, reverse=True)
    assert out["hooks are TrainerHookBase"] is True


def test_loggers_write_what_they_get(tmp_path):
    out = topic.logging_backends(steps=12)
    assert out["CSV rows read back"] == 12
    assert out["get_logger('tensorboard') type"] == "TensorboardLogger"
    # conftest points TORCH_TOUR_RUNS at a temporary folder.
    assert out["TensorBoard log dir"].startswith(str(tmp_path))


def test_configs_instantiate_real_objects():
    pytest.importorskip("hydra")
    out = topic.config_dataclasses()
    assert out["instantiated loss"] == "DQNLoss"
    assert out["instantiated transforms"] == ["StepCounter", "RewardSum"]
    assert out["SoftUpdateConfig (partial) then called"] == "SoftUpdate"
    assert "_target_: torchrl.data.replay_buffers.ReplayBuffer" in out["ReplayBufferConfig as YAML"]


def test_recorders_skip_frames_as_documented():
    out = topic.recorders(steps=12)
    assert out["pixels in the rollout"] == (12, 32, 32, 3)
    assert out["video tensor shape (batch, time, C, H, W)"] == (1, 6, 3, 32, 32)
    assert out["TensorDictRecorder saved (every 2nd step)"] == (5,)
    assert "rollout_tensordict.t" in out["files"]


def test_checkpoint_round_trip_leaves_rng_alone():
    numpy_state = np.random.get_state()[1].copy()  # noqa: NPY002
    state = (random.getstate(), numpy_state, torch.get_rng_state())
    out = topic.checkpoints()
    assert random.getstate() == state[0]
    assert (np.random.get_state()[1] == state[1]).all()  # noqa: NPY002
    assert torch.equal(torch.get_rng_state(), state[2])
    assert out["same online weights"] and out["same target weights"]
    assert out["replay buffer length"] == 10
    assert out["run_state value"] == {"frames": 10, "best_return": -1.5}
    assert out["rotation keeps"] == [
        "checkpoint-000000000002",
        "checkpoint-000000000003",
        "checkpoint-000000000004",
    ]
    assert out["RunCheckpointer.save(step) wrote at steps"] == [10, 20]
    assert out["StopOnSignal"].startswith("SIGINT turned into stop.requested = True")
