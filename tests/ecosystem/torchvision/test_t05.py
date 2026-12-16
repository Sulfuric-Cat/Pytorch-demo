"""Check that torchvision/05 shows what its comments claim about detection models."""

from __future__ import annotations

import pytest

pytest.importorskip("torchvision")

import torch

from torch_tour.ecosystem.torchvision import t05_detection_segmentation as topic
from torch_tour.env import Unavailable


def test_every_builder_is_registered():
    from torchvision import models

    registered = set(models.list_models())
    assert set(topic.detectors()) | set(topic.segmenters()) <= registered
    assert len(topic.detectors()) == len(models.list_models(module=models.detection))


def test_training_targets_follow_the_flip():
    images, targets = topic._targets("fasterrcnn_mobilenet_v3_large_320_fpn", 64)
    assert len(images) == len(targets) == 2
    # Mirroring maps x0 to 64 - x1.
    a, b = targets[0]["boxes"], targets[1]["boxes"]
    assert torch.allclose(b[:, 0], 64 - a[:, 2]) and torch.allclose(b[:, 2], 64 - a[:, 0])
    assert torch.equal(targets[1]["masks"], targets[0]["masks"].flip(-1))
    _, kp_targets = topic._targets("keypointrcnn_resnet50_fpn", 64)
    assert kp_targets[0]["keypoints"].shape == (1, 3, 3)


def test_train_mode_returns_losses_and_eval_mode_predictions():
    out = topic.detection_io(size=64)
    assert set(out["losses (train mode)"]) == {
        "loss_classifier",
        "loss_box_reg",
        "loss_objectness",
        "loss_rpn_box_reg",
    }
    assert set(out["predictions (eval mode)"]) == {"boxes", "labels", "scores"}
    assert "min_size=(64,)" in out["inside transform"]


def test_segmentation_returns_a_dict_of_full_resolution_logits():
    out = topic.segmentation_io(size=64)
    assert out["output keys"] == ["out"]
    assert out["shapes"]["out"] == "(1, 4, 64, 64)"
    assert set(out["label map"].unique().tolist()) == {0, 1, 2, 3}


def test_zoo_reports_output_heads():
    rows = topic.model_zoo(names=("ssdlite320_mobilenet_v3_large",), size=64)
    assert rows[0]["outputs"] == "boxes, scores, labels"


def test_pretrained_needs_the_download_switch():
    with pytest.raises(Unavailable, match="MB of COCO weights"):
        topic.pretrained_detection()
