"""Check that core/25 shows what its comments claim about init, parametrizations and pruning."""

from __future__ import annotations

import math

import pytest
import torch

from torch_tour.core import t25_init_parametrize as topic


def test_init_gallery_matches_theory():
    out = topic.init_gallery(fan=128)
    for row in out["table"]:
        if isinstance(row["expected std"], float) and row["expected std"] > 0:
            assert row["std"] == pytest.approx(row["expected std"], rel=0.1), row["init"]
    by_name = {row["init"]: row for row in out["table"]}
    assert by_name["zeros_"]["max"] == 0 and by_name["ones_"]["min"] == 1
    assert by_name["trunc_normal_(std=1, a=-2, b=2)"]["max"] <= 2
    assert by_name["sparse_(sparsity=0.9, std=0.01)"]["fraction zero"] == pytest.approx(
        0.9, abs=0.01
    )
    facts = out["facts"]
    assert facts["orthogonal_: W @ W.T == I"] and facts["dirac_: conv(x) == x"]
    assert facts["sparse_: zeros per column"] == [math.ceil(0.9 * 128)]
    assert facts["calculate_gain('relu')"] == pytest.approx(math.sqrt(2), abs=1e-4)
    assert facts["calculate_gain('tanh')"] == pytest.approx(5 / 3, abs=1e-4)


def test_default_init_vanishes_and_kaiming_keeps_relu_alive():
    default = topic.deep_signal(init="default (PyTorch)", activation="relu", depth=20)
    assert default["last / first activation std"] < 1e-3
    kaiming = topic.deep_signal(init="kaiming_normal", activation="relu", depth=20)
    assert 0.2 < kaiming["last / first activation std"] < 5
    assert 0.2 < kaiming["first / last gradient std"] < 5
    exploding = topic.deep_signal(init="normal std=1", activation="linear", depth=10)
    assert exploding["std of activations"][-1] > 1e8


def test_init_activation_grid():
    out = topic.init_activation_grid(depth=10, width=64)
    assert out["std"].shape == (len(topic.INITS), len(topic.ACTIVATIONS))
    rows, cols = out["rows"], out["columns"]
    kaiming_relu = out["std"][rows.index("kaiming_normal"), cols.index("relu")]
    tiny_relu = out["std"][rows.index("normal std=0.01"), cols.index("relu")]
    assert 0.1 < kaiming_relu < 10 and tiny_relu < 1e-10


def test_default_inits():
    out = topic.default_inits(in_features=64)
    assert out["Linear max |weight|"] <= out["Linear weight bound 1/sqrt(fan_in)"]
    measured, expected = out["Linear weight std (expected bound/sqrt(3))"]
    assert measured == pytest.approx(expected, rel=0.1)
    assert out["Conv2d fan_in = in_channels x kH x kW"] == 72
    assert out["Conv2d max |weight| <= 1/sqrt(fan_in)"] is True
    assert out["after weight.fill_(5) and reset_parameters(): max |weight| <= bound"] is True
    assert out["after orthogonal_ init: W W^T == I"] is True


@pytest.mark.parametrize("leave", [True, False])
def test_custom_parametrization(leave):
    out = topic.custom_parametrization(steps=10, leave_parametrized=leave)
    facts = out["facts"]
    assert torch.equal(out["weight"], out["weight"].T)
    assert facts["parameter names"] == ["bias", "parametrizations.weight.original"]
    assert facts["type(layer)"] == "ParametrizedLinear"
    assert facts["type_before_parametrizations(layer)"] == "Linear"
    assert facts["is a ParametrizationList"] is True
    assert facts["parametrization calls for 3 reads"] == 3
    assert facts["... inside parametrize.cached()"] == 1
    assert facts["after layer.weight = I: weight"] == [1.0, 1.0, 1.0, 1.0]
    assert torch.equal(out["original"], 0.5 * torch.eye(4))
    assert facts["transfer_parametrizations_and_params: target parametrized"] is True
    assert facts["after remove_parametrizations: type"] == "Linear"
    assert facts["weight == last constrained value"] is leave
    assert facts["weight == raw original"] is (not leave)


def test_builtin_parametrizations():
    ortho = topic.builtin_parametrizations(kind="orthogonal", steps=10)
    assert ortho["facts"]["W^T W == I"] is True
    assert all(abs(s - 1) < 1e-3 for s in ortho["largest singular value per step"])
    spectral = topic.builtin_parametrizations(kind="spectral_norm", steps=10)
    assert abs(spectral["facts"]["largest singular value (eval mode)"] - 1) < 0.1
    assert "parametrizations.weight.0._u" in spectral["facts"]["buffers"]
    wn = topic.builtin_parametrizations(kind="weight_norm", steps=10)["facts"]
    assert wn["weight == g * v / ||v|| (per row)"] and wn["g == row norms of the weight"]
    assert wn["parameters"]["parametrizations.weight.original0"] == (6, 1)


@pytest.mark.parametrize("amount", [0.25, 0.5])
def test_pruning_masks(amount):
    out = topic.pruning_methods(amount=amount)
    masks, facts = out["masks"], out["facts"]
    assert bool((masks["identity"] == 1).all())
    assert float(masks["l1_unstructured"].mean()) == pytest.approx(1 - amount, abs=0.01)
    rows = masks["ln_structured (n=2, rows)"]
    # Structured masks are constant along each row.
    assert bool((rows == rows[:, :1]).all())
    cols = masks["ln_structured (n=1, columns)"]
    assert bool((cols == cols[:1, :]).all())
    assert facts["weight == weight_orig * weight_mask"] is True
    assert facts["parameters / buffers after pruning"] == (["bias", "weight_orig"], ["weight_mask"])
    assert facts["is a PruningContainer"] is True
    assert facts[f"fraction kept after {amount} then 0.5"] == pytest.approx(
        (1 - amount) * 0.5, abs=0.02
    )
    assert facts["is_pruned before remove"] and not facts["is_pruned after remove"]
    assert facts["after remove: parameters"] == ["bias", "weight"]
    kept = facts["global_unstructured(0.5): fraction kept per layer"]
    # The layer with 10x larger weights keeps most of them under global ranking.
    assert kept[1] == max(kept)
    assert facts["hook class per method"]["ThresholdPruning (|w| > 0.15)"] == "ThresholdPruning"


def test_magnitude_pruning_beats_random():
    out = topic.prune_accuracy(steps=150)
    acc = out["accuracy"]
    half = out["sparsity"].index(0.5)
    assert acc["global L1 (magnitude)"][0] > 0.8
    assert acc["global L1 (magnitude)"][half] > acc["random (mean of 5 draws)"][half]


def test_gradient_clipping():
    facts = topic.gradient_clipping(max_norm=1.0, clip_value=0.05)["facts"]
    assert facts["== get_total_norm"] and facts["two-stage result == clip_grad_norm_"]
    assert facts["global norm after clip_grad_norm_"] == pytest.approx(1.0, abs=1e-4)
    assert facts["direction kept by norm clipping (cosine)"] == pytest.approx(1.0, abs=1e-5)
    assert facts["direction kept by value clipping (cosine)"] < 0.99
    assert facts["largest |element| after clip_grad_value_"] <= 0.05 + 1e-7
    assert facts["norm_type=inf returns the largest |element|"] is True
    assert "non-finite" in facts["error_if_nonfinite=True with a NaN gradient"]


def test_bn_fusion_is_exact():
    out = topic.bn_fusion()
    for key in (
        "conv + bn == fused conv",
        "linear + bn == fused linear",
        "fuse_conv_bn_weights gives the same conv",
        "fuse_linear_bn_weights gives the same linear",
        "fused weight == w * gamma / sqrt(var + eps)",
    ):
        assert out[key] is True, key
    assert out["conv had a bias / fused conv has a bias"] == (False, True)
    assert out["fusing a module in training mode"].startswith("AssertionError")


def test_parameter_utilities():
    out = topic.parameter_utilities()
    count, length = out["number of parameters == vector length"]
    assert count == length == 4 * 3 + 3 + 3 * 2 + 2
    assert out["vector_to_parameters applied the step"] is True
    assert out["functional_call with zero params: output"] == [0.0, 0.0]
    assert out["... model's own weights untouched"] is True
    assert out["stateless.functional_call deprecated"] is True
    assert out["conv weight strides after channels_last"] == (27, 1, 9, 3)
    assert out["both convs converted"] and out["conv3d weight is channels_last_3d"]
    assert out["Flatten() (start_dim=1): (2, 3, 4, 5) ->"] == (2, 60)
    assert out["Flatten(0, 1): ->"] == (6, 4, 5)
    assert out["Unflatten(1, (3, 4, 5)) restores"] is True
