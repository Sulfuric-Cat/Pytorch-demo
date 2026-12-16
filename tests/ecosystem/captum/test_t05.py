"""Check what captum/05 claims about attribution metrics and robustness."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("captum")

from torch_tour.ecosystem.captum import t05_metrics_robustness as topic


def test_metrics_are_reported_for_every_method():
    out = topic.infidelity_sensitivity(n_perturb=8)
    assert [r["method"] for r in out["rows"]] == [
        "Saliency",
        "InputXGradient",
        "IntegratedGradients",
        "DeepLift",
        "GuidedBackprop",
        "SmoothGrad",
    ]
    for row in out["rows"]:
        assert row["infidelity"] >= 0 and row["sensitivity_max"] >= 0


def test_sensitivity_grows_with_the_radius():
    small = topic.infidelity_sensitivity(radius=0.01, n_perturb=8)["rows"]
    large = topic.infidelity_sensitivity(radius=0.3, n_perturb=8)["rows"]
    grows = [b["sensitivity_max"] > a["sensitivity_max"] for a, b in zip(small, large, strict=True)]
    assert sum(grows) >= 5


def test_attacks_lower_accuracy_within_the_budget():
    out = topic.attack_accuracy(epsilons=(0.0, 0.1, 0.2), show_epsilon=0.1)
    for name in ("FGSM", "PGD"):
        curve = out["accuracy"][name]
        assert curve[0] > 0.95
        assert curve[2] < curve[0] - 0.4
    # At a small budget PGD is at least as strong as FGSM.
    assert out["accuracy"]["PGD"][1] <= out["accuracy"]["FGSM"][1]
    assert out["largest pixel change (FGSM)"] <= 0.1 + 1e-6
    clean = out["examples"]["clean"]
    assert out["examples"]["PGD"].min() >= 0 and out["examples"]["PGD"].max() <= 1
    assert (out["examples"]["PGD"] - clean).abs().max() <= 0.1 + 1e-6


def test_min_noise_reports_the_flipping_level_or_none():
    out = topic.min_noise(n_images=6)
    levels = [r["smallest std that flips it"] for r in out["rows"]]
    assert any(level is None for level in levels)
    for row in out["rows"]:
        if row["smallest std that flips it"] is not None:
            assert 0 < row["smallest std that flips it"] <= 1.5
            assert row["prediction then"] != row["class"]


def test_comparator_summarises_each_attack_and_resets():
    out = topic.compare_attacks()
    rows = {r["attack"]: r["mean"] for r in out["rows"]}
    assert rows["Original"] == 1.0
    assert rows["rotate 90"] < 0.6 < rows["mirror left-right"]
    assert {"Gaussian noise Mean Attempt", "Gaussian noise Min Attempt"} <= set(rows)
    assert rows["Gaussian noise Min Attempt"] <= rows["Gaussian noise Mean Attempt"]
    assert out["summary after reset"] == {}


def test_gaussian_noise_attack_keeps_a_valid_image():
    torch.manual_seed(0)
    out = topic.gaussian_noise(torch.rand(2, 1, 4, 4), std=5.0)
    assert out.min() >= 0 and out.max() <= 1
