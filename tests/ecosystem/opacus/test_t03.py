"""Check what opacus/03 claims about privacy accounting and schedulers."""

from __future__ import annotations

import pytest

pytest.importorskip("opacus")

from torch_tour.ecosystem.opacus import t03_accounting as topic


def test_accountants_grow_and_are_ordered():
    out = topic.epsilon_vs_steps(steps=600, points=3)
    curves = out["epsilon"]
    for values in curves.values():
        assert values == sorted(values)
    rdp, gdp, prv = (
        curves[k][-1] for k in ("RDPAccountant", "GaussianAccountant", "PRVAccountant")
    )
    assert rdp > prv > gdp
    for row in out["rows"]:
        assert row["is an IAccountant"]
        # Identical consecutive steps share one history entry.
        assert row["history"] == [(1.0, 0.01, 600)]


def test_tighter_accountant_needs_less_noise():
    out = topic.noise_for_target(target_epsilon=2.0, epochs=5)
    rows = {r["accountant"]: r for r in out["rows"]}
    assert rows["prv"]["noise multiplier"] < rows["rdp"]["noise multiplier"]
    for row in rows.values():
        assert row["epsilon of the planned run"] == pytest.approx(2.0, abs=0.03)


def test_dp_sgd_privacy_numbers():
    out = topic.dp_sgd_privacy()
    assert out["steps"] == 14063
    assert 1 < out["epsilon (RDP)"] < 4
    assert out["epsilon (PRV), for comparison"] < out["epsilon (RDP)"]
    assert out["optimal Renyi order alpha"] > 1


def test_step_hook_records_every_step_and_state_round_trips():
    out = topic.accountant_state(steps=12)
    assert out["history after the steps"] == [(1.3, 0.032, 12)]
    assert out["restored accountant gives the same epsilon"] is True


def test_schedules_follow_their_rules():
    out = topic.schedules(epochs=6, gamma=0.5, step_size=2)
    noise = out["noise multiplier"]
    assert noise["constant"] == [1.5] * 6
    assert noise["ExponentialNoise"][:3] == pytest.approx([1.5, 0.75, 0.375])
    assert noise["StepNoise"] == pytest.approx([1.5, 1.5, 0.75, 0.75, 0.375, 0.375])
    assert noise["LambdaNoise"][2] == pytest.approx(1.5 / 1.1)
    clip = out["max grad norm"]
    assert clip["StepGradClip"] == pytest.approx([1.0, 1.0, 0.5, 0.5, 0.25, 0.25])
    assert clip["LambdaGradClip"][3] == pytest.approx(1.3)
    # Less noise spends more privacy.
    assert out["epsilon"]["ExponentialNoise"][-1] > out["epsilon"]["constant"][-1]
