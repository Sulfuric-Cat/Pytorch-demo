"""Check what captum/04 claims about layer and neuron attribution."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("captum")

from torch_tour.ecosystem.captum import t04_layer_neuron as topic


@pytest.mark.parametrize(("layer", "shape"), [("conv1", (6, 16, 16)), ("conv2", (8, 8, 8))])
def test_layer_methods_return_the_layer_shape(layer, shape):
    out = topic.layer_gallery(layer=layer)
    rows = {r["method"]: r for r in out["rows"]}
    assert len(rows) == 12
    for name, row in rows.items():
        expected = (1, *shape[1:]) if name == "LayerGradCam" else shape
        assert row["result shape"] == expected, name
    # LRP with the default rules is gradient x activation, also at a layer.
    assert rows["LayerLRP"]["total"] == pytest.approx(
        rows["LayerGradientXActivation"]["total"], rel=1e-4
    )


def test_grad_cam_is_upsampled_to_the_image():
    out = topic.grad_cam(layer="conv2")
    assert out["coarse shape"] == (8, 8)
    for name in topic.CLASSES:
        assert out["upsampled"][name].shape == (16, 16)
        assert (out["upsampled"][name] >= 0).all()
    predicted = out["predicted class"]
    strength = {k: float(v.sum()) for k, v in out["coarse"].items()}
    assert max(strength, key=strength.get) == predicted
    signed = topic.grad_cam(relu=False)
    assert any((v < 0).any() for v in signed["coarse"].values())


def test_conductance_and_layer_ig_are_complete_at_every_layer():
    out = topic.layer_completeness(n_steps=64)
    for row in out["rows"]:
        gap = row["F(x) - F(baseline)"]
        assert row["conductance total"] == pytest.approx(gap, abs=0.05)
        assert row["layer IG total"] == pytest.approx(gap, abs=0.05)
        assert row["per-unit correlation"] > 0.99
    assert out["input IG total"] == pytest.approx(out["rows"][0]["F(x) - F(baseline)"], abs=0.05)


def _field(i: int) -> tuple[int, int]:
    # conv2 at pooled index i reads pooled i-1..i+1 = pixels 2i-2..2i+3, and
    # conv1 widens that by one pixel on each side.
    return max(0, 2 * i - 3), min(15, 2 * i + 4)


@pytest.mark.parametrize(("row", "col"), [(3, 3), (0, 0), (7, 2)])
def test_neuron_maps_stay_in_the_receptive_field(row, col):
    out = topic.neuron_gallery(row=row, col=col)
    assert len(out["rows"]) == 9
    assert all(r["NeuronAttribution"] for r in out["rows"])
    gradient = out["maps"]["NeuronGradient"]
    nonzero = (gradient.abs() > 0).nonzero()
    (r_lo, r_hi), (c_lo, c_hi) = _field(row), _field(col)
    assert int(nonzero[:, 0].min()) >= r_lo and int(nonzero[:, 0].max()) <= r_hi
    assert int(nonzero[:, 1].min()) >= c_lo and int(nonzero[:, 1].max()) <= c_hi
    # The whole-channel selector reaches the whole image.
    whole = out["maps"]["NeuronGradient, whole channel"]
    assert (whole.abs() > 0).sum() > (gradient.abs() > 0).sum()


def test_neuron_integrated_gradients_sum_to_the_unit_activation_change():
    out = topic.neuron_gallery(row=3, col=3)
    rows = {r["method"]: r for r in out["rows"]}
    # From a black image to this one, conv2's unit changes by activation - activation(0).
    from captum.attr import LayerActivation

    model = topic.train_shapes()["model"]
    zero_activation = LayerActivation(model, model.conv2).attribute(torch.zeros(1, 1, 16, 16))
    change = out["unit activation"] - float(zero_activation[0, 0, 3, 3])
    assert rows["NeuronIntegratedGradients"]["total"] == pytest.approx(change, abs=0.05)
    assert rows["NeuronDeepLift"]["total"] == pytest.approx(change, abs=1e-3)
