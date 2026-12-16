"""Check that torchvision/03 shows what its comments claim about TVTensors."""

from __future__ import annotations

import pytest

pytest.importorskip("torchvision")

from torch_tour.ecosystem.torchvision import t03_tv_tensors as topic


def test_which_operations_keep_the_subclass():
    ops = topic.tv_tensor_basics()["operations"]
    assert ops["img + 1"] == "Tensor"
    assert ops["img + 1 inside set_return_type('TVTensor')"] == "Image"
    assert ops["img.clone()"] == "Image" and ops["img.to(torch.float32)"] == "Image"
    assert ops["img.float()"] == "Tensor"
    assert ops["wrap(tensor, like=boxes)"].startswith("BoundingBoxes")
    shapes = {r["name"]: r["shape"] for r in topic.tv_tensor_basics()["types"]}
    assert shapes["Image from (H, W)"] == "(1, 5, 7)"


def test_axis_aligned_formats_round_trip_and_rotated_ones_refuse():
    out = topic.box_formats(angle=10)
    rows = {r["format"]: r for r in out["rows"]}
    assert rows["XYWH"]["values"] == [24.0, 30.0, 48.0, 32.0]
    assert rows["CXCYWH"]["values"] == [48.0, 46.0, 48.0, 32.0]
    assert all(rows[f]["back to XYXY equals"] for f in ("XYXY", "XYWH", "CXCYWH"))
    assert "rotated" in out["rotated to XYXY"]
    assert len(rows["XYXYXYXY (rotated, beta)"]["values"]) == 8


@pytest.mark.parametrize("crop", ["RandomIoUCrop", "RandomZoomOut + RandomIoUCrop"])
@pytest.mark.parametrize("seed", [0, 2])
def test_labels_masks_and_boxes_stay_aligned(crop, seed):
    out = topic.detection_pipeline(crop=crop, seed=seed)
    assert len(out["labels after"]) == len(out["boxes after"]) == out["masks after"]
    assert set(out["labels after"]) <= {1, 2, 3}
    for x0, y0, x1, y1 in out["boxes after"]:
        assert 0 <= x0 < x1 <= 128 and 0 <= y0 < y1 <= 128


def test_zoom_out_never_drops_objects():
    assert topic.detection_pipeline(crop="RandomZoomOut", seed=1)["labels after"] == [1, 2, 3]


def test_clamp_and_sanitize():
    soft = topic.clamp_and_sanitize(shift=24, clamping_mode="soft")
    none = topic.clamp_and_sanitize(shift=24, clamping_mode="None")
    assert soft["SanitizeBoundingBoxes: labels"] == [1, 2]
    assert none["SanitizeBoundingBoxes: labels"] == [1]
    # Without automatic clamping the box sticks out until clamped explicitly.
    assert none["after shifting right by 24 (clamping_mode=None)"][1][2] == 74
    assert none['ClampBoundingBoxes("hard")'][1][2] == 64
    assert soft["SanitizeKeyPoints"] == [[34, 10]]
    assert max(x for x, _ in soft["ClampKeyPoints / F.clamp_keypoints"]) == 63


def test_rotated_boxes_keep_their_area():
    out = topic.rotated_boxes(angle=45)
    assert out["total area, rotated after"] == pytest.approx(out["total box area before"])
    assert out["total area, axis-aligned after"] > 1.5 * out["total box area before"]


def test_uniform_temporal_subsample_spreads_frames_evenly():
    out = topic.video_subsample(num_samples=4, frames=16)
    assert out["frame indices picked"] == [0, 5, 10, 15]
    assert out["output shape"] == (4, 3, 64, 64) and out["output type"] == "Video"
    assert out["functional gives the same frames"] is True
