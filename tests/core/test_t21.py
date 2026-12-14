"""Check that core/21 shows what its comments claim about activations, norms and dropout."""

from __future__ import annotations

import math

import torch

from torch_tour.core import t21_activations_norms as topic


def test_gallery_covers_every_activation_and_matches_functional():
    out = topic.activation_gallery()
    rows = {row["activation"].split("(")[0].strip(): row for row in out["summary"]}
    assert len(out["summary"]) == 23
    assert all(row["functional == module"] for row in out["summary"])
    assert set(out["families"]) == {"rectifiers", "smooth rectifiers", "squashing", "shrinkage"}
    # Dead region of ReLU: half of a symmetric grid passes no gradient.
    assert abs(rows["ReLU"]["zero-gradient share"] - 0.5) < 0.01
    assert rows["LeakyReLU"]["zero-gradient share"] == 0.0
    # The default grid reaches past 6, so ReLU6's cap is visible.
    assert rows["ReLU6"]["max"] == 6.0
    assert math.isclose(rows["Sigmoid"]["max slope"], 0.25, abs_tol=1e-6)
    # The smooth "swish-like" curves dip below zero and are not monotonic.
    assert not rows["GELU"]["monotonic"] and not rows["SiLU"]["monotonic"]
    assert not rows["Mish"]["monotonic"]
    assert rows["SELU"]["max slope"] > 1.0


def test_derivative_is_the_autograd_derivative():
    out = topic.activation_gallery(points=101, x_range=2.0)
    x = torch.tensor(out["x"])
    tanh = out["families"]["squashing"]["Tanh"]
    assert torch.allclose(torch.tensor(tanh["f'(x)"]), 1 - torch.tanh(x) ** 2, atol=1e-5)
    leaky = out["families"]["rectifiers"]["LeakyReLU(0.1)"]
    assert set(round(v, 4) for v in leaky["f'(x)"]) <= {0.1, 1.0}


def test_parametric_random_and_inplace():
    out = topic.parametric_and_inplace(channels=5)
    assert out["PReLU(num_parameters=5) parameters"] == 5
    assert out["d(sum PReLU(x)) / d(slope)"] == -3.0
    train = out["RReLU train: -1 maps to"]
    assert len(set(train)) > 1 and all(-0.5 <= v <= -0.1 for v in train)
    assert len(set(out["RReLU eval: -1 maps to"])) == 1
    assert out["GLU([1, 2 | 0, 100])"] == [[0.5, 2.0]]
    assert all(entry["same tensor"] for entry in out["in-place functions"].values())
    assert out["in-place functions"]["F.relu_"]["input is now"] == [0, 0, 0, 1, 2]
    assert out["sigmoid then relu_ then backward"].startswith("RuntimeError")


def test_temperature_sharpens_and_flattens():
    cold = topic.softmax_family(temperature=0.1)["facts"]
    warm = topic.softmax_family(temperature=1.0)["facts"]
    hot = topic.softmax_family(temperature=5.0)["facts"]
    assert cold["max probability"] > warm["max probability"] > hot["max probability"]
    entropy = lambda facts: facts["entropy (nats); uniform would be"][0]  # noqa: E731
    assert entropy(cold) < entropy(warm) < entropy(hot) < math.log(5)
    assert warm["log(softmax([0, -200]))"][1] == float("-inf")
    assert warm["log_softmax([0, -200])"] == [0.0, -200.0]
    assert warm["hard sample is one-hot"] and warm["hard sample still has a gradient"]
    assert warm["softmin(x) == softmax(-x)"] and warm["Softmax2d == Softmax(dim=-3)"]


def test_adaptive_softmax_is_a_distribution_with_fewer_weights():
    out = topic.adaptive_log_softmax(classes=1000, features=64)
    assert out["parameters"] < out["parameters of a full Linear(features, classes)"]
    assert out["head outputs (head classes + one per tail cluster)"] == 100 + 2
    assert out["tail cluster projection widths"] == [16, 4]
    assert out["log_prob rows are distributions"] and out["loss == -mean(output)"]
    assert out["output == log_prob gathered at the target"]


def test_norm_axes_maps():
    out = topic.norm_axes(batch=4, channels=6, groups=2)
    maps = out["maps"]
    sample, channel = out["probe"]
    column = torch.zeros(4, 6)
    column[:, channel] = 1
    row = torch.zeros(4, 6)
    row[sample] = 1
    assert torch.equal(maps["BatchNorm1d"], column)
    assert torch.equal(maps["LayerNorm"], row) and torch.equal(maps["RMSNorm"], row)
    assert maps["InstanceNorm1d"].sum() == 1 and maps["InstanceNorm1d"][sample, channel] == 1
    assert maps["GroupNorm(2 groups)"][sample].tolist() == [1, 1, 1, 0, 0, 0]
    assert maps["LocalResponseNorm(3)"][sample].tolist() == [0, 1, 1, 1, 0, 0]
    rows = {row["layer"]: row for row in out["rows"]}
    assert rows["BatchNorm1d"]["mean per channel (over batch, length)"] < 1e-5
    assert rows["LayerNorm"]["mean per sample (over channels, length)"] < 1e-5
    # RMSNorm rescales but does not centre.
    assert rows["RMSNorm"]["mean per sample (over channels, length)"] > 0.1
    assert rows["LocalResponseNorm(3)"]["input entries one output depends on"] == 3
    # GroupNorm with one group pools like LayerNorm; with C groups like InstanceNorm.
    assert torch.equal(topic.norm_axes(groups=1)["maps"]["GroupNorm(1 groups)"], row)
    assert topic.norm_axes(groups=6)["maps"]["GroupNorm(6 groups)"].sum() == 1


def test_batchnorm_running_statistics():
    out = topic.batchnorm_train_eval(momentum=0.1, batches=100, batch_size=64)
    facts = out["facts"]
    assert abs(facts["running_mean (true mean is 3)"] - 3) < 0.5
    assert abs(facts["running_var (true variance is 4)"] - 4) < 1.0
    assert facts["num_batches_tracked"] == 100
    # Eval before training divides by the initial running_var of 1: std stays near 2.
    assert facts["eval-mode output std on fresh data, before any batch"] > 1.5
    assert abs(facts["eval-mode output std on fresh data, at the end"] - 1) < 0.25
    assert facts["train mode, input (1, 4)"].startswith("ValueError")
    assert facts["eval mode, input (1, 4)"] == (1, 4)
    assert facts["momentum=None after batch means 1, 2, 6"] == 3.0
    assert facts["track_running_stats=False: buffers"] == 0
    # The first update follows running = (1 - m) * running + m * batch.
    one = topic.batchnorm_train_eval(momentum=1.0, batches=1, batch_size=512)
    assert abs(one["running_mean"][1] - 3) < 0.4


def test_norm_family_matches_functional():
    rows = topic.norm_family()
    names = [row["layer"] for row in rows]
    for expected in ("LazyBatchNorm2d", "LazyInstanceNorm3d", "SyncBatchNorm", "RMSNorm"):
        assert expected in names
    assert all(row["functional == module"] in (True, "") for row in rows)
    by_name = {row["layer"]: row for row in rows}
    assert (
        by_name["InstanceNorm1d"]["parameters"] == 0 and by_name["InstanceNorm1d"]["buffers"] == []
    )
    # The lazy variant has different defaults: affine weights and running statistics.
    assert by_name["LazyInstanceNorm1d"]["parameters"] == 12
    assert "running_mean" in by_name["LazyInstanceNorm1d"]["buffers"]
    assert "SyncBatchNorm" in by_name["SyncBatchNorm.convert_sync_batchnorm(model)"]["note"]


def test_dropout_scaling_and_modes():
    out = topic.dropout_masks(p=0.75, seed=1)
    facts = out["facts"]
    assert facts["value of a surviving unit; 1 / (1 - p)"] == (4.0, 4.0)
    assert abs(facts["mean of 100000 units after dropout (expectation 1)"] - 1) < 0.05
    assert abs(facts["share of units dropped"] - 0.75) < 0.02
    mean, std = facts["AlphaDropout on N(0,1): mean, std"]
    assert abs(mean) < 0.05 and abs(std - 1) < 0.05
    assert facts["Dropout on N(0,1): mean, std"][1] > 1.5
    assert facts["eval(): dropout is the identity"]
    assert facts["F.dropout(x) default drops (training=True)"]
    assert facts["F.alpha_dropout(x) default is the identity (training=False)"]
    # Channel-wise dropout: every row is either all zero or all kept.
    rows = out["masks"]["Dropout1d: whole channels (rows)"]
    assert all(len(set(row.tolist())) == 1 for row in rows)
    assert set(out["masks"]["Dropout: single elements"].flatten().tolist()) <= {0.0, 4.0}


def test_linear_layers():
    out = topic.linear_layers(in_features=5, out_features=2)
    assert out["Linear weight shape (out, in)"] == (2, 5)
    assert out["Linear on (2, 5, in) gives"] == (2, 5, 2)
    assert out["Bilinear weight shape (out, in1, in2)"] == (2, 5, 6)
    assert out["Linear == x @ W.T + b"] and out["Bilinear == einsum('bi,kij,bj->bk') + bias"]
    assert out["LazyLinear inferred weight shape"] == (2, 5)
    assert out["Identity returns the same tensor object"] is True


def test_low_precision_reports_instead_of_crashing():
    out = topic.low_precision_matmul()
    assert out["ScalingType members"][:2] == ["TensorWise", "RowWise"]
    assert "NO_SWIZZLE" in out["SwizzleType members"]
    # Every attempted kernel either ran or left a readable reason; nothing raised.
    for key in ("grouped_mm", "scaled_mm (TensorWise)", "scaled_addmm", "scaled_grouped_mm"):
        assert out[key].startswith(("ran", "not available here"))
    if out["grouped_mm"].startswith("ran"):
        assert out["grouped_mm == per-expert loop"] is True
    if out["scaled_mm (TensorWise)"].startswith("ran"):
        # 8-bit floats are coarse: the product is close to, not equal to, float32.
        error = out["scaled_mm max error vs float32 matmul"]
        assert 0 < error < 0.2 * out["largest entry of the float32 result"]
