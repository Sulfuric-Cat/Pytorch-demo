"""Check what captum/02 claims about perturbation-based attribution."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("captum")

from torch_tour.ecosystem.captum import t02_perturbation as topic


@pytest.mark.parametrize(("window", "stride"), [(4, 2), (3, 2), (5, 3), (1, 1)])
def test_occlusion_needs_one_row_per_window_position_plus_one(window, stride):
    out = topic.occlusion(window=window, stride=stride)
    assert out["forward rows"] == out["window positions"] + 1
    # Batching 32 perturbations per call: far fewer calls than rows.
    assert out["forward calls"] == 1 + -(-out["window positions"] // 32)


def test_occlusion_clamps_the_stride_to_the_window():
    out = topic.occlusion(window=2, stride=4)
    assert out["stride used"] == 2


@pytest.mark.parametrize(
    ("kind", "groups"),
    [("pixels", 256), ("2x2 blocks", 64), ("4x4 blocks", 16), ("rows", 16), ("quadrants", 4)],
)
def test_feature_masks_and_ablation_cost(kind, groups):
    mask = topic.feature_mask(kind)
    assert mask.shape == (1, 1, 16, 16)
    assert sorted(mask.unique().tolist()) == list(range(groups))
    out = topic.feature_ablation(mask=kind)
    assert out["features"] == groups
    assert out["forward rows"] == groups + 1
    # Every pixel of a group carries the group's single score.
    attribution = out["attribution"]
    for g in (0, groups - 1):
        assert attribution[mask[0, 0] == g].unique().numel() == 1


def test_methods_rank_the_informative_features_first():
    pytest.importorskip("sklearn")
    out = topic.tabular_agreement()
    for name, per_feature in out["mean |attribution| per feature"].items():
        values = list(per_feature.values())
        # Feature a dominates for every method; c beats the noise for the Shapley family.
        assert values[0] == max(values), name
    exact = out["mean |attribution| per feature"]["ShapleyValues"]
    assert (
        exact["a: linear"]
        > exact["b: sine"]
        > exact["c: weak"]
        > max(exact["d: noise"], exact["e: noise"], exact["f: noise"])
    )
    corr = out["correlation"]
    names = out["methods"]
    sv, svs = names.index("ShapleyValues"), names.index("ShapleyValueSampling")
    fp = names.index("FeaturePermutation")
    assert corr[sv, svs] > 0.99
    assert corr[sv, fp] < corr[sv, svs]
    rows = {r["method"]: r for r in out["rows"]}
    # Exact Shapley values: one call per ordering of 6 features plus the original.
    assert rows["ShapleyValues"]["forward calls"] == 720 + 1
    assert rows["ShapleyValues"]["mean |error| vs exact Shapley"] == 0.0
    assert rows["FeatureAblation"]["forward rows"] == 8 * 7


def test_lime_surrogates_agree_except_the_shrunk_sgd_ones():
    pytest.importorskip("sklearn")
    out = topic.lime_surrogates()
    rows = {r["surrogate"]: r for r in out["rows"]}
    assert len(rows) == 6
    assert all(r["forward rows"] == 200 for r in rows.values())
    maps = out["maps"]
    lasso, ridge = maps["SkLearnLasso (Lime default)"], maps["SkLearnRidge"]
    assert torch.corrcoef(torch.stack([lasso.flatten(), ridge.flatten()]))[0, 1] > 0.95
    assert (
        rows["SGDLasso"]["largest |coefficient|"]
        < 0.5 * rows["SkLearnLasso (Lime default)"]["largest |coefficient|"]
    )


def test_lime_base_puts_the_bar_superpixels_first():
    pytest.importorskip("sklearn")
    out = topic.lime_base(index=0)
    assert out["true class"] == "vertical bar"
    coefficients = out["coefficients (one per superpixel)"]
    # The bar of image 0 lies in the third column of superpixels.
    column_totals = coefficients.sum(0)
    assert int(column_totals.argmax()) == 2


def test_estimators_get_closer_to_exact_shapley_with_more_budget():
    pytest.importorskip("sklearn")
    rows = topic.shapley_convergence(budgets=(10, 320))["rows"]
    for name in ("ShapleyValueSampling", "KernelShap"):
        errors = [r["mean |error|"] for r in rows if r["method"] == name]
        assert errors[1] < errors[0] / 3


def test_kernel_shap_sampler_prefers_small_and_large_coalitions():
    out = topic.kernel_shap_samples(n_features=6)
    counts = out["count"]
    assert out["first two draws"] == [[[1] * 6], [[0] * 6]]
    assert counts[0] == 1 and counts[6] == 1
    assert counts[1] > counts[3] and counts[5] > counts[3]
