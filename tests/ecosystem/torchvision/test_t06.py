"""Check that torchvision/06 shows what its comments claim about video and flow models."""

from __future__ import annotations

import pytest

pytest.importorskip("torchvision")

import torch

from torch_tour.ecosystem.torchvision import t06_video_flow as topic
from torch_tour.env import Unavailable


def test_every_video_builder_is_listed():
    from torchvision import models

    assert set(topic.video_models()) == set(models.list_models(module=models.video))


def test_input_limits_come_from_the_metadata():
    assert topic._input_shape("r3d_18", 4, 32) == (1, 3, 4, 32, 32)
    assert topic._input_shape("mvit_v2_s", 4, 32) == (1, 3, 16, 224, 224)
    assert topic._input_shape("s3d", 4, 32) == (1, 3, 14, 224, 224)


def test_video_classifier_output():
    (row,) = topic.video_classifiers(names=("r3d_18",), frames=4, size=32)
    assert row["output"] == "(1, 400)" and row["enum matches"] is True


def test_preset_moves_time_behind_channels():
    out = topic.video_preprocessing("r3d_18", frames=8)
    assert out["after the preset (C, T, H, W)"] == ((3, 8, 112, 112), "torch.float32")


def test_frame_pair_has_the_requested_motion():
    first, second = topic._frame_pair(5, -2, 128)
    assert torch.equal(second[:, 10:-10, 10:-10], first[:, 12:-8, 5:-15])


def test_raft_returns_one_flow_per_update():
    out = topic.raft_flow(num_flow_updates=3)
    assert out["number of returned flows"] == 3
    assert out["flow shape"] == (1, 2, 128, 128)
    assert out["true flow"].dtype == torch.uint8


def test_pretrained_needs_the_download_switch():
    with pytest.raises(Unavailable, match="MB of weights"):
        topic.pretrained_flow()
