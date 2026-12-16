"""Check what opacus/05 claims about fast gradient clipping and distributed DP."""

from __future__ import annotations

import pytest

pytest.importorskip("opacus")

from torch_tour.ecosystem.opacus import t05_fast_clipping as topic
from torch_tour.env import missing


def test_fast_paths_give_the_same_gradient_with_far_less_state():
    out = topic.ghost_clipping(batch=32, width=128)
    rows = out["rows"]
    standard = rows[0]["per-sample state held (bytes)"]
    # The standard path keeps one float32 per example and parameter.
    assert standard == 32 * out["parameters"] * 4
    for row in rows[1:]:
        assert row["max |gradient - standard|"] < 1e-6
        assert row["per-sample state held (bytes)"] < standard / 100
        assert row["loss type"] == "DPTensorFastGradientClipping"


def test_engine_returns_the_wrapped_criterion():
    out = topic.ghost_with_engine(epochs=1)
    assert out["criterion"] == "DPLossFastGradientClipping"
    assert out["optimizer"] == "DPOptimizerFastGradientClipping"
    assert out["epsilon"] > 0


@pytest.mark.skipif(missing("gloo") is not None, reason="needs the gloo backend")
@pytest.mark.parametrize(
    ("clipping", "optimizer"),
    [
        ("flat", "DistributedDPOptimizer"),
        ("ghost", "DistributedDPOptimizerFastGradientClipping"),
    ],
)
def test_two_ranks_stay_in_sync(clipping, optimizer):
    out = topic.distributed_dp(clipping=clipping, steps=3)
    rows = out["rows"]
    assert rows[0]["sum of weights before DPDDP"] != rows[1]["sum of weights before DPDDP"]
    assert rows[1]["sum of weights after DPDDP"] == rows[0]["sum of weights before DPDDP"]
    assert out["replicas identical after training"] is True
    assert {r["optimizer"] for r in rows} == {optimizer}
    assert out["optimizer class for this setting"] == optimizer
    assert rows[0]["sampler"] == "DistributedUniformWithReplacementSampler"
    # Each rank draws its own Poisson batch.
    assert out["local batch sizes"][0] != out["local batch sizes"][1]
