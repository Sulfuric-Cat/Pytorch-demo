"""Check that torchrl/02 shows what its comments claim about transforms and batched envs."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("torchrl")

from torch_tour.ecosystem.torchrl import t02_transforms as topic


@pytest.fixture(scope="module")
def gallery():
    return {row["transform"]: row for row in topic.transform_gallery(steps=4)}


def test_gallery_covers_every_listed_transform(gallery):
    assert set(gallery) == set(topic._GALLERY_NAMES)
    assert gallery["CatFrames"]["spec changes"] == "+ observation:frames (12,) float32"
    assert gallery["BinarizeReward"]["spec changes"] == "~ reward:reward (1,) float32 -> (1,) int8"
    assert "+ observation:episode_reward" in gallery["RewardSum"]["spec changes"]
    assert gallery["ExcludeTransform"]["spec changes"] == "- observation:action_mask"
    assert gallery["StepCounter"]["value at the last step"].item() == 4


def test_frame_skip_recomputes_one_transition_on_a_stateless_env():
    from torch_tour.ecosystem.torchrl.t01_envs_specs import make_point_mass

    with torch.random.fork_rng():
        torch.manual_seed(0)
        plain = make_point_mass().rollout(3)
        torch.manual_seed(0)
        skipped = topic.rl_envs.TransformedEnv(
            make_point_mass(), topic.T.FrameSkipTransform(2)
        ).rollout(3)
    assert skipped["next", "step_count"].squeeze(-1).tolist() == [1, 2, 3]
    torch.testing.assert_close(skipped["next", "reward"], 2 * plain["next", "reward"])


def test_normalization_shrinks_the_scale_gap():
    out = topic.observation_normalization(frames=400)
    raw_ratio = out["raw std"][:2].mean() / out["raw std"][2:].mean()
    assert raw_ratio > 3
    for name in ("ObservationNorm std", "VecNormV2 std"):
        assert (out[name] > 0.3).all() and (out[name] < 2.0).all(), name
    assert out["state position != normalized observation[:2]"]


def test_step_counter_truncates_and_counters_restart():
    out = topic.episode_bookkeeping(max_steps=10, steps=35)
    assert out["episode ends at"] == [9, 19, 29]
    assert out["truncated"].sum() == 3 and out["terminated"].sum() == 0
    assert out["is_init"].nonzero().flatten().tolist() == [0, 10, 20, 30]
    assert out["traj_count"].tolist()[:21] == [0] * 10 + [1] * 10 + [2]
    assert out["steps"][10].item() == 0


def test_reward_transforms_follow_their_formulas():
    curves = topic.reward_transforms(steps=20)["curves"]
    raw = curves["raw"]
    torch.testing.assert_close(curves["RewardScaling(loc=1, scale=0.5)"], raw * 0.5 + 1.0)
    torch.testing.assert_close(curves["RewardClipping(-0.5, 0)"], raw.clamp(-0.5, 0.0))
    assert set(curves["BinarizeReward"].tolist()) == {0.0}
    to_go = curves["reward to go (gamma 0.9)"]
    # The last step of the first episode (index 19) has only its own reward.
    torch.testing.assert_close(to_go[19], raw[19])
    torch.testing.assert_close(to_go[18], raw[18] + 0.9 * raw[19])


def test_cat_frames_pads_with_the_first_frame():
    out = topic.frame_stacking(frames=3)
    first = out["stacked"][0].reshape(3, 2)
    assert torch.equal(first[0], first[1]) and torch.equal(first[1], first[2])
    second = out["stacked"][1].reshape(3, 2)
    # One step later the oldest frame drops out on the left.
    assert torch.equal(second[:2], first[1:])
    assert out["spec shape of 'stacked'"] == (6,)


def test_image_pipeline_shapes():
    shapes = topic.image_pipeline(size=32, crop=16)["shapes"]
    assert shapes["pixels"] == "(3, 32, 32) float32"
    assert shapes["resized"] == "(3, 16, 16) float32"
    assert shapes["gray"] == "(1, 16, 16) float32"
    assert shapes["gray_stack"] == "(3, 16, 16) float32"


def test_composing_and_unwrapping():
    out = topic.composing_transforms()
    assert out["order after insert_transform(0, InitTracker())"] == [
        "InitTracker",
        "StepCounter",
        "RewardSum",
    ]
    assert out["auto-unwrapped: base_env"] == "PointMassEnv"
    assert out["nested: base_env"] == "TransformedEnv"


def test_action_discretizer_uses_interval_midpoints():
    out = topic.action_transforms(intervals=5)
    assert out["discretized action spec"] == "MultiCategorical"
    assert out["force sent to the env for 0, 1, ..."] == pytest.approx([-0.8, -0.4, 0, 0.4, 0.8])
    assert out["ActionMask: every random action legal"] is True
