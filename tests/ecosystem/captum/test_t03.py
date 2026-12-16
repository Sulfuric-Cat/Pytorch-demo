"""Check what captum/03 claims about NoiseTunnel, baselines and the visualization helpers."""

from __future__ import annotations

import random

import pytest
import torch

pytest.importorskip("captum")

from matplotlib import cm
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from torch_tour.ecosystem.captum import t03_noise_visualization as topic


def test_noise_tunnel_variants():
    out = topic.noise_tunnel(nt_samples=8)
    maps = out["maps"]
    assert set(maps) == {"Saliency (no noise)", "smoothgrad", "smoothgrad_sq", "vargrad"}
    assert (maps["smoothgrad_sq"] >= 0).all() and (maps["vargrad"] >= 0).all()
    assert out["has_convergence_delta()"] is False
    with_ig = topic.noise_tunnel(base="IntegratedGradients", nt_samples=4)
    assert with_ig["has_convergence_delta()"] is True


def test_without_noise_smoothgrad_is_the_plain_map_and_vargrad_vanishes():
    out = topic.noise_tunnel(nt_samples=4, stdevs=0.0)
    maps = out["maps"]
    assert torch.allclose(maps["smoothgrad"], maps["Saliency (no noise)"], atol=1e-6)
    assert maps["vargrad"].abs().max() < 1e-10


def test_baselines_change_the_total_to_explain():
    out = topic.baseline_gallery()
    for row in out["rows"]:
        assert abs(row["delta"]) < 0.1
    rows = {r["baseline"]: r for r in out["rows"]}
    # The blurred bar still looks like a bar to the model: little is left to explain.
    assert rows["blurred"]["F(baseline)"] > rows["zeros"]["F(baseline)"]
    assert rows["blurred"]["sum of attributions"] < rows["zeros"]["sum of attributions"]


def test_product_baselines_cover_the_product_and_restore_random_state():
    state = random.getstate()
    out = topic.product_baselines()
    assert random.getstate() == state
    assert out["distinct combinations"] == out["expected"] == 6
    assert all("Paris / France" in k or "Lima / Peru" in k for k in out["combinations"])


def test_text_attribution_both_ways_agree_and_model_is_restored():
    out = topic.text_attribution(n_sentences=6)
    assert out["same as configure_interpretable_embedding_layer"] is True
    assert out["embedding while configured"] == "InterpretableEmbeddingBase"
    assert out["embedding after remove"] == "Embedding"
    assert out["reference sentence"] == ["<pad>"] * 6
    # The sentiment words carry the decision.
    sentiment = set(topic.POSITIVE) | set(topic.NEGATIVE)
    for words, scores in zip(out["sentences"], out["per-word attribution"], strict=True):
        top = words[int(scores.argmax())]
        assert top in sentiment
    assert "<table" in out["html"] and "Word Importance" in out["html"]


def test_image_visualization_returns_figures_without_pyplot():
    before = plt.get_fignums()
    out = topic.image_visualization()
    assert isinstance(out["figure"], Figure) and isinstance(out["multiple"], Figure)
    assert len(out["multiple"].axes) == 5
    assert plt.get_fignums() == before
    refused = topic.image_visualization(method="masked_image", sign="all")
    assert refused["figure"] is None and "both positive and negative" in refused["refused"]


@pytest.mark.parametrize("method", ["overlay_individual", "overlay_combined", "colored_graph"])
def test_timeseries_visualization_finds_the_bump_and_cleans_up(method):
    before = plt.get_fignums()
    out = topic.timeseries_visualization(method=method)
    assert plt.get_fignums() == before
    # The shim is gone again.
    assert not hasattr(cm, "get_cmap")
    per_channel = out["attribution per channel (sum |.|)"]
    assert per_channel[out["true channel"]] > per_channel[1 - out["true channel"]]
    assert out["validation accuracy"] > 0.9
