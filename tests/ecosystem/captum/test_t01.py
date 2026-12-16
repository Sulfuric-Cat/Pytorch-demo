"""Check what captum/01 claims about gradient-based attribution."""

from __future__ import annotations

import copy

import pytest
import torch

pytest.importorskip("captum")

from captum.attr import LRP, DeepLift, InputXGradient

from torch_tour.ecosystem.captum import t01_gradient_attribution as topic


@pytest.fixture(scope="module")
def trained():
    return topic.train_shapes()


def test_the_model_learns_the_shapes(trained):
    assert trained["accuracy"] > 0.95
    assert not any(p.requires_grad for p in trained["model"].parameters())


def test_hierarchy_puts_every_method_under_attribution():
    out = topic.class_hierarchy()
    children = {child for child, _ in out["edges"]}
    assert {"IntegratedGradients", "LayerGradCam", "NeuronConductance", "Occlusion"} <= children
    parents = dict(out["edges"])
    assert parents["DeepLiftShap"] == "DeepLift"
    assert parents["KernelShap"] == "Lime"
    rows = {r["class"]: r for r in out["rows"]}
    assert "LayerAttribution" in rows["LayerGradCam"]["families"]
    assert "PerturbationAttribution" in rows["Occlusion"]["families"]


def test_gallery_runs_all_ten_methods_and_reports_deltas():
    out = topic.gradient_gallery(index=0)
    assert len(out["maps"]) == 10
    assert all(m.shape == (16, 16) for m in out["maps"].values())
    rows = {r["method"]: r for r in out["rows"]}
    assert rows["Saliency"]["mean |delta|"] is None
    assert rows["IntegratedGradients"]["has_convergence_delta()"] is True
    assert rows["Saliency"]["has_convergence_delta()"] is False
    # Saliency was asked for absolute values.
    assert (out["maps"]["Saliency"] >= 0).all()
    # DeepLift with a zero baseline is complete on this network.
    assert rows["DeepLift"]["mean |delta|"] < 1e-3


def test_integrated_gradients_is_complete_and_converges():
    out = topic.integrated_gradients(n_steps=64)
    gap = out["F(image) - F(baseline)"]
    assert out["sum of attributions"] == pytest.approx(gap, abs=0.05 * abs(gap) + 1e-3)
    assert out["convergence delta"] == pytest.approx(out["compute_convergence_delta (same)"])
    curves = out["|delta| by rule"]
    # More steps help: the 64-step error is below the 2-step error for every rule.
    assert all(c[-1] < c[0] for c in curves.values())
    # The trapezoid rule converges slowly on this network: it is the worst at 64 steps.
    assert curves["riemann_trapezoid"][-1] == max(c[-1] for c in curves.values())


def test_max_pool_breaks_deeplift_completeness_with_nonzero_baselines(trained):
    image, cls, _ = topic.pick(trained, 0)
    baseline = trained["x_train"][:1]
    with topic.quiet():
        _, delta = DeepLift(trained["model"]).attribute(
            image, baselines=baseline, target=cls, return_convergence_delta=True
        )
        averaged = copy.deepcopy(trained["model"])
        averaged.pool = torch.nn.AvgPool2d(2)
        _, delta_avg = DeepLift(averaged).attribute(
            image, baselines=baseline, target=cls, return_convergence_delta=True
        )
    assert abs(float(delta)) > 0.1
    assert abs(float(delta_avg)) < 1e-3


def test_default_lrp_equals_input_x_gradient(trained):
    image, cls, _ = topic.pick(trained, 3)
    with topic.quiet():
        lrp = LRP(copy.deepcopy(trained["model"])).attribute(image.clone(), target=cls)
        ixg = InputXGradient(trained["model"]).attribute(image.clone().requires_grad_(), target=cls)
    assert torch.allclose(lrp, ixg, atol=1e-4)


def test_lrp_rules_lose_relevance_differently():
    out = topic.lrp_rules_compared()
    deltas = [r["delta"] for r in out["rows"]]
    assert len(set(round(d, 4) for d in deltas)) == len(deltas)
    for row in out["rows"]:
        assert row["sum of relevance"] + row["delta"] == pytest.approx(
            row["output score"], rel=1e-4
        )


def test_shap_methods_return_one_delta_per_baseline_or_sample():
    out = topic.shap_baselines(n_baselines=5, n_samples=7)
    assert out["DeepLiftShap deltas (one per baseline)"].shape == (5,)
    assert out["GradientShap deltas (one per sample)"].shape == (7,)
