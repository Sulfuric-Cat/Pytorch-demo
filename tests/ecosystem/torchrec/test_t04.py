"""Check that torchrec/04 shows what its comments claim about rec metrics."""

from __future__ import annotations

import pytest

pytest.importorskip("torchrec")

import torch

from torch_tour.ecosystem.torchrec import t04_metrics as topic


def test_reference_formulas():
    p = torch.tensor([0.2, 0.8, 0.6, 0.4])
    y = torch.tensor([0.0, 1.0, 1.0, 0.0])
    assert topic.rank_auc(p, y) == 1.0
    # Predicting the base rate everywhere gives NE = 1.
    assert topic.normalized_entropy(torch.full((4,), 0.5), y) == pytest.approx(1.0)


def test_stream_matches_formulas_and_window_reacts_first():
    out = topic.metric_stream(batches=30, window_size=300, drift_at=15, drift=4.0)
    facts = out["facts"]
    checks = [k for k in facts if "==" in k]
    assert len(checks) == 7 and all(facts[k] for k in checks)
    assert facts["should_compute() true at batches"] == [5, 10, 15, 20, 25, 30]
    series = out["series"]
    # After the drift the model under-predicts: calibration falls, faster in the window.
    assert series["window_calibration"][-1] < series["lifetime_calibration"][-1] < 1.0
    assert series["window_ctr"][-1] > series["lifetime_ctr"][-1]
    assert "lifetime_auc" not in series and "window_auc" in series
    # Before the window has filled, window and lifetime agree.
    assert series["window_ne"][0] == series["lifetime_ne"][0]


@pytest.mark.parametrize("weighted", [False, True])
def test_gallery_matches_direct_formulas(weighted):
    out = topic.metric_gallery(samples=1000, weighted=weighted)
    facts = out["facts"]
    assert facts["all checked values match"] is True
    assert facts["checked against a formula"] >= 17
    assert facts["metrics"] == len(topic.GALLERY)
    keys = {(r["metric"], r["key"]) for r in out["rows"]}
    assert ("auc", "window_auc") in keys and ("ne", "window_ne") not in keys


def test_ndcg_reports_one_minus_ndcg():
    for exponential in (False, True):
        facts = topic.ndcg_sessions(exponential_gain=exponential)["facts"]
        assert facts["match"] is True
        assert facts["get_required_inputs()"] == ["session_id"]
    perfect = topic.ndcg_sessions(noise=0.0)["facts"]
    assert perfect["reported lifetime_ndcg"] == pytest.approx(0.0, abs=1e-9)


def test_weights_undo_negative_down_sampling():
    facts = topic.multi_task(weight_negatives=10.0)["facts"]
    assert facts["fused == unfused"] is True
    true_rate = facts["true click rate (all examples)"]
    assert facts["unweighted click rate of kept examples"] > 2 * true_rate
    assert facts["weighted lifetime_ctr (click task)"] == pytest.approx(true_rate, abs=0.02)
