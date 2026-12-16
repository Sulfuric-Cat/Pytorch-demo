"""Check that torchvision/08 shows what its comments claim about the drawing utilities."""

from __future__ import annotations

import pytest

pytest.importorskip("torchvision")

import torch

from torch_tour.ecosystem.torchvision import t08_utils as topic


@pytest.mark.parametrize(("nrow", "padding"), [(4, 2), (3, 0), (8, 5)])
def test_grid_size_formula(nrow, padding):
    out = topic.grid(nrow=nrow, padding=padding)
    assert out["grid shape"][1:] == out["expected (rows * (64 + pad) + pad)"]


def test_scale_each_stretches_every_image():
    plain = topic.grid(padding=0, nrow=8)["grid"]
    each = topic.grid(padding=0, nrow=8, normalize=True, scale_each=True)["grid"]
    # The first image spans only [0, 1/8]; after scale_each it reaches 1.
    assert plain[:, :, :64].max() <= 0.126
    assert each[:, :, :64].max() == pytest.approx(1.0)


def test_drawing_returns_new_tensors():
    out = topic.draw_boxes()
    assert out["input unchanged"] is True and out["drawn"].dtype == torch.uint8
    assert out["dtype for a float input"] == "torch.float32"


def test_label_map_and_instance_masks_draw_the_same():
    a = topic.draw_masks(from_label_map=False)["drawn"]
    b = topic.draw_masks(from_label_map=True)["drawn"]
    assert torch.equal(a, b)


def test_hidden_keypoints_are_not_drawn():
    shown = topic.draw_skeleton()["drawn"]
    hidden = topic.draw_skeleton(hide_right_hand=True)["drawn"]
    # The right hand sits at (88, 60); hiding it leaves the background there.
    assert not torch.equal(shown[:, 60, 88], hidden[:, 60, 88])
    assert torch.all(hidden[:, 60, 88] == 40)


def test_flow_colors_are_scale_invariant():
    out = topic.flow_colors(size=32, scale=3.0)
    assert out["scale invariant"] is True
    assert out["batched output shape"] == (5, 3, 8, 8)


def test_png_is_lossless_and_jpeg_is_not():
    assert topic.save_roundtrip(fmt="png")["identical to the rounded grid"] is True
    assert topic.save_roundtrip(fmt="jpg")["identical to the rounded grid"] is False
