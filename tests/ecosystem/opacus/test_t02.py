"""Check what opacus/02 claims about per-sample gradients and the DP optimizers."""

from __future__ import annotations

import pytest

pytest.importorskip("opacus")

from torch_tour.ecosystem.opacus import t02_grad_samples as topic


def test_all_ways_agree_on_per_sample_gradients():
    out = topic.per_sample_gradients(batch=8)
    assert len(out["rows"]) == 5
    for row in out["rows"]:
        assert row["max |difference| to torch.func"] < 1e-5
    assert out["grad_sample shapes"]["0.weight"] == (8, 4, 1, 3, 3)


def test_dp_step_is_clip_sum_noise_divide():
    out = topic.dp_step(noise_multiplier=1.0, max_grad_norm=0.5, batch=32)
    assert out["summed_grad equals the manual sum of clipped gradients"] is True
    assert out["final gradient equals (sum + noise) / batch"] is True
    assert float(out["clipped norms"].max()) <= 0.5 + 1e-5
    assert out["norm of the noise"] == pytest.approx(
        out["expected noise norm (std x sqrt(params))"], rel=0.15
    )


def test_without_noise_and_clipping_the_gradient_is_the_plain_mean():
    out = topic.dp_step(noise_multiplier=0.0, max_grad_norm=100.0)
    assert out["share of examples clipped"] == 0.0
    assert out["norm of the noise"] == 0.0
    assert out["cosine(final gradient, non-private mean gradient)"] == pytest.approx(1.0, abs=1e-5)


def test_more_batch_means_less_relative_noise():
    small = topic.dp_step(batch=16)["cosine(final gradient, non-private mean gradient)"]
    large = topic.dp_step(batch=512)["cosine(final gradient, non-private mean gradient)"]
    assert large > small


def test_per_layer_thresholds_bound_each_parameter_and_the_total():
    out = topic.per_layer_clipping(max_grad_norm=0.5)
    for row in out["rows"]:
        assert row["max norm after"] <= row["threshold"] + 1e-5
    assert out["largest overall per-sample norm after clipping"] <= out["bound sqrt(sum c_i^2)"]
    assert out["summed_grad matches per-parameter clipping"] is True


def test_adaptive_bound_moves_toward_the_target_quantile():
    out = topic.adaptive_clipping(target_quantile=0.9, steps=150)
    assert out["mean share unclipped over the last half"] == pytest.approx(0.9, abs=0.08)
    low = topic.adaptive_clipping(target_quantile=0.5, steps=150)
    assert low["final bound"] < out["final bound"]


def test_conv_grad_sample_by_hand_matches_opacus():
    out = topic.conv_by_hand()
    assert out["max |by hand - Opacus|"] < 1e-5
    assert out["unfolded patches shape (N, C*k*k, positions)"] == (4, 9, 256)
    assert out["clone_module gives an equal state dict"] is True
