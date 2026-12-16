"""Check that torchvision/07 shows what its comments claim about torchvision.ops."""

from __future__ import annotations

import pytest

pytest.importorskip("torchvision")

import torch

from torch_tour.ecosystem.torchvision import t07_ops as topic


def test_per_class_nms_keeps_at_least_as_many_boxes():
    for threshold in (0.3, 0.5, 0.7):
        out = topic.nms_demo(iou_threshold=threshold)
        assert out["kept (batched_nms)"] >= out["kept (nms)"]
        assert out["kept indices are sorted by score"] is True
    assert topic.nms_demo(iou_threshold=0.2)["kept (nms)"] < topic.nms_demo(0.8)["kept (nms)"]


def test_only_iou_is_flat_when_boxes_do_not_overlap():
    out = topic.iou_variants(steps=81)
    far = out["offsets"].abs() > 45
    assert torch.all(out["scores"]["IoU"][far] == 0)
    for name in ("GIoU", "DIoU", "CIoU"):
        values = out["scores"][name][out["offsets"] > 45]
        assert torch.all(values[1:] < values[:-1])
    assert out["loss equals 1 - score"] is True
    # Identical boxes score 1 on every measure.
    centre = out["offsets"].abs().argmin()
    assert all(float(v[centre]) == pytest.approx(1.0, abs=1e-5) for v in out["scores"].values())


def test_box_utilities():
    out = topic.box_utilities(min_size=40)
    assert out["masks_to_boxes + 1 on x2, y2 equals the scene boxes"] is True
    clipped = torch.tensor(out["clip_boxes_to_image (the last two stuck out)"])
    assert clipped.min() >= 0 and clipped.max() <= 128
    # The clipped 8-pixel-wide box is the one that remove_small_boxes drops.
    assert 4 not in out["remove_small_boxes(min_size=40) keeps indices"]


def test_focal_loss():
    out = topic.focal_loss(gamma=2.0)
    assert out["focal with gamma=0 equals alpha * CE"] is True
    # alpha * (1 - 0.9)^2 = 0.0025.
    assert out["loss ratio focal/CE at p=0.9"] == pytest.approx(0.0025, rel=1e-3)


def test_roi_ops():
    out = topic.roi_pooling(output_size=5)
    assert out["output shape (boxes, C, size, size)"] == (3, 3, 5, 5)
    assert out["RoIAlign module with (index, box) rows equals roi_align"] is True
    assert out["RoIPool module equals roi_pool"] is True


def test_position_sensitive_bins_read_their_own_channel():
    out = topic.position_sensitive(output_size=3)
    expected = torch.arange(9, dtype=torch.float32).view(3, 3)
    assert torch.equal(out["ps_roi_align bins"], expected)
    assert torch.equal(out["ps_roi_pool bins"], expected)


def test_multiscale_level_assignment_follows_the_formula():
    out = topic.pyramid()
    assert out["level chosen"] == out["formula floor(4 + log2(side / 56))"]
    assert out["FPN output shapes"]["pool"] == (1, 24, 4, 4)


def test_layer_contracts():
    out = topic.layers()
    assert out["deform_conv2d with zero offsets equals conv2d"] is True
    assert out["deform_conv2d with a zero mask is all zeros"] is True
    assert out["FrozenBatchNorm2d has no trainable parameters"] is True
    assert all(0 < s < 1 for s in out["SqueezeExcitation channel scales (sigmoid, in (0, 1))"])


def test_regularisers_rescale_and_vanish_in_eval():
    out = topic.regularisers(p=0.3, block_size=5)
    assert out["eval mode is the identity"] is True
    assert out["kept scale"] > 1.0
    assert out["stochastic_depth 'row': share of samples dropped"] == pytest.approx(0.3, abs=0.06)
    with pytest.raises(ValueError, match="odd"):
        topic.regularisers(block_size=4)
