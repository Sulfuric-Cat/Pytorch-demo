"""Check that core/20 shows what its comments claim about convolution, pooling and resampling."""

from __future__ import annotations

import pytest
import torch

from torch_tour.core import t20_conv_layers as topic


def test_kernels_do_what_their_names_say():
    out = topic.hand_made_kernels(size=32)
    assert torch.allclose(out["filtered"]["identity"], out["image"])
    # A blur of a non-negative image stays inside the image's range.
    assert out["filtered"]["box blur"].max() <= out["image"].max() + 1e-6
    # Edge filters sum to zero, so flat regions (the centre of the square) give zero.
    q = 32 // 8
    assert out["filtered"]["laplacian (all edges)"][2 * q, 2 * q].abs() < 1e-6
    assert out["nn.Conv2d with the same weights gives the same result"] is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"stride": 2},
        {"stride": 3, "kernel": 2},
        {"padding": 2, "dilation": 2, "kernel": 5},
        {"groups": 2},
        {"transposed": True, "stride": 2},
        {"transposed": True, "stride": 3, "padding": 1, "dilation": 2},
    ],
)
def test_output_size_formula_matches_real_layers(kwargs):
    out = topic.conv_output_size(**kwargs)
    assert out["formula matches"] is True
    assert out["coverage"].shape == (out["predicted size per dimension"], 12)


def test_output_size_details():
    assert topic.conv_output_size(stride=3, kernel=2)["input positions never used"] == 4
    # groups divides the number of weights.
    full = topic.conv_output_size(groups=1)["parameters (2d, with bias)"]
    grouped = topic.conv_output_size(groups=4)["parameters (2d, with bias)"]
    assert (full - 4) == 4 * (grouped - 4)
    assert "error" in topic.conv_output_size(groups=3)
    assert "error" in topic.conv_output_size(kernel=7, dilation=3)


def test_conv_family_matches_functional_and_lazy():
    rows = topic.conv_family()
    assert len(rows) == 6
    assert all(row["functional == module"] for row in rows)
    assert all(row["lazy layer became"] == row["layer"] for row in rows)
    by_name = {row["layer"]: row for row in rows}
    # A transposed layer stores its weight as (in_channels, out_channels, ...).
    assert by_name["Conv2d"]["weight"][:2] == (4, 3)
    assert by_name["ConvTranspose2d"]["weight"][:2] == (3, 4)


def test_unfold_fold_identities():
    overlapping = topic.unfold_fold(kernel=3, stride=1)
    assert overlapping["conv2d == weight @ unfold(x)"] is True
    assert overlapping["fold(unfold(x)) == x"] is False
    assert overlapping["fold(unfold(x)) / count == x (on covered pixels)"] is True
    assert overlapping["overlap count"].max() == 9
    tiled = topic.unfold_fold(kernel=2, stride=2)
    assert tiled["fold(unfold(x)) == x"] is True and tiled["pixels in no patch"] == 0


def test_padding_rules():
    out = topic.padding_gallery(pad=2, value=9.0)
    one_d = {name.split("Pad")[0]: t.flatten().tolist() for name, t in out["1d"].items()}
    assert one_d["Zero"] == [0, 0, 1, 2, 3, 4, 5, 0, 0]
    assert one_d["Constant"] == [9, 9, 1, 2, 3, 4, 5, 9, 9]
    assert one_d["Reflection"] == [3, 2, 1, 2, 3, 4, 5, 4, 3]
    assert one_d["Replication"] == [1, 1, 1, 2, 3, 4, 5, 5, 5]
    assert one_d["Circular"] == [4, 5, 1, 2, 3, 4, 5, 1, 2]
    assert all(out["F.pad mode equals the layer"].values())
    assert out["F.pad(x, (-1, -1, 0, 0)) crops to"] == (1, 1, 3, 1)
    left = out["Conv1d padding_mode: value seen left of each position"]
    assert [left[m][0] for m in ("zeros", "reflect", "replicate", "circular")] == [0, 2, 1, 5]
    assert {row["3d: (1,1,3,3,3) ->"] for row in out["shapes"]} == {(1, 1, 7, 7, 7)}


def test_pooling_relations():
    out = topic.pooling_gallery(kernel=2, stride=2, norm_type=1.0)
    two_d = out["2d"]
    # With a 6x6 input, adaptive pooling to 3x3 is pooling with kernel 2, stride 2.
    assert torch.equal(two_d["AdaptiveMaxPool2d(3)"], two_d["MaxPool2d(2, 2)"])
    assert torch.equal(two_d["AdaptiveAvgPool2d(3)"], two_d["AvgPool2d(2, 2)"])
    # LPPool with p=1 on non-negative data is a sum: 4 times the average.
    assert torch.allclose(two_d["LPPool2d(p=1, 2, 2)"], 4 * two_d["AvgPool2d(2, 2)"])
    assert torch.isclose(two_d["AdaptiveAvgPool2d(1)"].squeeze(), two_d["input"].mean())
    assert out["options"]["MaxPool2d(2, ceil_mode=True) on 5x5"] == (3, 3)
    assert out["options"]["AvgPool2d(..., count_include_pad=False) corner"] == 4.0
    assert all(row["functional == module"] for row in out["family"])
    assert len(out["family"]) == 17


def test_max_unpool_restores_only_the_maxima():
    out = topic.max_unpool(seed=3)
    assert out["non-zero values kept"] == 4
    restored, original = out["unpooled"], out["input"]
    assert torch.equal(restored[restored != 0], original[restored != 0])
    assert out["with output_size=[5]"] == (1, 1, 5)
    assert all(same for _, same in out["family"].values())


@pytest.mark.parametrize(
    ("kernel", "stride", "uniform"), [(3, 2, False), (4, 2, True), (2, 2, True), (5, 3, False)]
)
def test_checkerboard_depends_on_kernel_and_stride(kernel, stride, uniform):
    out = topic.transposed_checkerboard(kernel=kernel, stride=stride)
    assert out["interior is uniform (transposed)"] is uniform
    assert out["kernel divisible by stride"] is uniform
    assert out["interior is uniform (upsample + conv)"] is True


def test_vision_layers():
    out = topic.vision_layers(factor=2)
    assert out["PixelShuffle output shape"] == (1, 1, 4, 4)
    assert out["PixelShuffle output (channel ids as values)"][:2, :2].tolist() == [[0, 1], [2, 3]]
    assert out["PixelUnshuffle restores the input"] is True
    assert out["UpsamplingBilinear2d == Upsample('bilinear', align_corners=True)"] is True
    assert out["... == Upsample('bilinear') with the default align_corners"] is False
    assert out["ChannelShuffle(2) on channels 0..5"] == [0, 3, 1, 4, 2, 5]


def test_interpolate_antialias_and_align_corners():
    plain = topic.interpolate_modes(scale=0.25, antialias=False)
    smooth = topic.interpolate_modes(scale=0.25, antialias=True)
    # The right half has one bright column in three: its true average is 1/3.
    error = lambda out: (out["images"]["bilinear"][:, 3:] - 1 / 3).abs().max()  # noqa: E731
    assert error(smooth) < 0.1 < error(plain)
    facts = topic.interpolate_modes(scale=3.0)["facts"]
    assert facts["linear [0, 10] -> 5, align_corners=True"] == [0.0, 2.5, 5.0, 7.5, 10.0]
    assert facts["bicubic range"][1] > 1.0 and facts["bilinear range"] == (0.0, 1.0)
    assert facts["output size"] == (72, 72)


def test_spatial_transform():
    still = topic.spatial_transform(angle=0.0)
    assert torch.allclose(still["warped"], still["input"], atol=1e-5)
    half_turn = topic.spatial_transform(angle=180.0)
    assert torch.allclose(half_turn["warped"], half_turn["input"].flip(0, 1), atol=1e-4)
    assert still["grid shape"] == (1, 48, 48, 2) and still["gradient reaches theta"] is True


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"layers": 4, "kernel": 3}, 9),
        ({"layers": 3, "kernel": 3, "stride": 2}, 15),
        ({"layers": 4, "kernel": 3, "dilation": 2}, 17),
        ({"layers": 3, "kernel": 2, "stride": 3}, 14),
    ],
)
def test_receptive_field_formula_matches_autograd(kwargs, field):
    out = topic.receptive_field(**kwargs)
    assert out["theoretical size"] == field
    assert out["formula matches measurement"] is True
    # The effective field is much smaller than the theoretical one for stride 1.
    if kwargs.get("stride", 1) == 1 and kwargs.get("dilation", 1) == 1:
        assert out["pixels with at least half the peak weight"] < out["pixels in the field"] / 4


def test_receptive_field_reports_too_small_input():
    assert "error" in topic.receptive_field(layers=6, kernel=5, stride=2)
