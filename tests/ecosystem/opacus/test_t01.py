"""Check what opacus/01 claims about DP-SGD with the PrivacyEngine."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("opacus")

import itertools

from torch_tour.ecosystem.opacus import t01_privacy_engine as topic


def test_epsilon_only_grows_and_batches_vary():
    records = list(topic.train_private(epochs=2, eval_every=5))
    eps = [r.epsilon for r in records if r.step >= 5]
    assert all(b >= a for a, b in itertools.pairwise(eps))
    assert eps[-1] > eps[0] > 0
    # Poisson sampling: the batch size is random around 25.
    sizes = {r.batch_size for r in records}
    assert len(sizes) > 3 and 15 < sum(sizes) / len(sizes) < 35


def test_without_noise_epsilon_is_infinite():
    records = list(topic.train_private(noise_multiplier=0.0, epochs=1))
    assert math.isinf(records[-1].epsilon)


def test_more_noise_means_smaller_epsilon_and_lower_accuracy():
    rows = topic.privacy_utility(noise_multipliers=(0.0, 1.0, 8.0), epochs=4)["rows"]
    plain, clip_only, sigma1, sigma8 = rows
    assert math.isinf(plain["epsilon"]) and math.isinf(clip_only["epsilon"])
    assert sigma1["epsilon"] > sigma8["epsilon"]
    assert sigma8["accuracy"] < plain["accuracy"] - 0.1


@pytest.mark.parametrize("target", [1.0, 4.0])
def test_make_private_with_epsilon_spends_the_budget(target):
    out = topic.with_target_epsilon(target_epsilon=target, epochs=2)
    assert out["steps taken"] == out["planned steps"]
    assert out["epsilon spent"] <= target
    assert out["epsilon spent"] == pytest.approx(target, rel=0.05)


def test_checkpoint_restores_weights_and_accountant():
    out = topic.checkpoint_roundtrip(steps=10)
    assert out["weights restored"] is True
    assert out["accountant history restored"] == out["accountant history saved"]
    assert out["accountant history saved"][0][2] == 10
    assert out["epsilon after loading"] == out["epsilon before saving"]
    assert "privacy_accountant_state_dict" in out["keys returned by load_checkpoint"]
