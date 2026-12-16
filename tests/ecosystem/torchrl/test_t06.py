"""Check that torchrl/06 shows what its comments claim about losses and value estimators."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("torchrl")

from torch_tour.ecosystem.torchrl import t06_objectives as topic


@pytest.fixture(scope="module")
def gallery():
    return {row["loss"]: row for row in topic.loss_gallery()}


def test_every_loss_runs_and_trains_all_its_parameters(gallery):
    assert set(gallery) == set(topic._LOSSES)
    for name, row in gallery.items():
        graded, total = row["parameters with a gradient"].split(" / ")
        assert graded == total, name
        assert row["is a LossModule"]


def test_loss_terms_and_targets(gallery):
    assert gallery["DQNLoss"]["loss terms"] == "loss"
    assert gallery["ClipPPOLoss"]["loss terms"] == "loss_critic, loss_entropy, loss_objective"
    assert "clip_fraction" in gallery["ClipPPOLoss"]["other outputs"]
    assert gallery["SACLoss"]["loss terms"] == "loss_actor, loss_alpha, loss_qvalue"
    assert gallery["SACLoss"]["target network"] == "SoftUpdate"
    assert gallery["CrossQLoss"]["target network"] == "-"
    assert gallery["ClipPPOLoss"]["target network"] == "-"


def test_lambda_interpolates_between_td0_and_td1():
    out = topic.value_estimators(lmbda=0.9)
    assert out["TD(lambda) == GAE"] is True
    zero = topic.value_estimators(lmbda=0.0)["advantages"]
    torch.testing.assert_close(zero["TD(lambda=0.0)"], zero["TD(0)"], atol=1e-5, rtol=0)
    one = topic.value_estimators(lmbda=1.0)["advantages"]
    torch.testing.assert_close(one["TD(lambda=1.0)"], one["TD(1)"], atol=1e-4, rtol=0)


def test_td1_is_the_discounted_return_minus_value_within_an_episode():
    out = topic.value_estimators(gamma=0.9, max_steps=15, steps=15)
    reward, target = out["reward"], out["value targets"]["TD(1)"]
    # At the last step of a truncated episode the target bootstraps; one step
    # earlier it is r_t + gamma * target_{t+1}.
    torch.testing.assert_close(target[-2], reward[-2] + 0.9 * target[-1], atol=1e-5, rtol=0)


def test_make_value_estimator_switches_class():
    out = topic.loss_value_estimator()
    assert out["TD0: estimator class"] == "TD0Estimator"
    assert out["TDLambda: estimator class"] == "TDLambdaEstimator"
    assert out["GAE: estimator class"] == "GAE"


def test_target_updates():
    out = topic.target_updates(eps=0.9, interval=3, steps=6)
    soft = out["SoftUpdate(eps=0.9)"]
    assert soft[0] == pytest.approx(1.0)
    assert soft[3] == pytest.approx(0.9**3, rel=1e-4)
    assert out["HardUpdate(interval=3)"] == [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
