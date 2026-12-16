"""Check that torchvision/01 shows what its comments claim about v2 transforms."""

from __future__ import annotations

import pytest

pytest.importorskip("torchvision")

import torch
from torchvision import tv_tensors

from torch_tour.ecosystem.torchvision import t01_transforms as topic


def test_scene_is_consistent():
    sc = topic.scene(64)
    assert isinstance(sc["image"], tv_tensors.Image) and sc["image"].dtype == torch.uint8
    assert sc["masks"].shape == (3, 64, 64)
    # Each box encloses its mask exactly.
    for m, (x0, y0, x1, y1) in zip(sc["masks"], sc["boxes"].int().tolist(), strict=True):
        assert m[y0:y1, x0:x1].sum() == m.sum()


def test_seeded_restores_the_global_generator():
    before = torch.random.get_rng_state()
    with topic.seeded(123):
        torch.rand(3)
    assert torch.equal(torch.random.get_rng_state(), before)


def test_geometry_sizes_and_identity_at_zero_strength():
    out = topic.geometry_gallery(strength=0.5, size=64)
    assert out["sizes"]["Pad(16, reflect)"] == (96, 96)
    assert out["sizes"]["Resize(40)"] == (40, 40)
    still = topic.geometry_gallery(strength=0.0, size=64)
    assert torch.equal(still["images"]["RandomRotation(±0°)"], still["images"]["original"])


def test_color_gallery_is_seeded():
    a = topic.color_gallery(strength=0.7, seed=3, size=32)["images"]
    b = topic.color_gallery(strength=0.7, seed=3, size=32)["images"]
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_antialias_reduces_aliasing():
    on = topic.interpolation_modes(scale=0.25, antialias=True)
    off = topic.interpolation_modes(scale=0.25, antialias=False)
    key = "mean abs difference from antialiased bilinear"
    assert on[key]["BILINEAR"] < 1.0 < off[key]["BILINEAR"]
    # Nearest ignores the antialias flag.
    assert on[key]["NEAREST"] == off[key]["NEAREST"]


def test_conversions_scale_only_with_scale_true():
    rows = {r["step"]: r for r in topic.conversions()["rows"]}
    assert rows["ToDtype(float32)"]["max"] == 255.0
    assert rows["ToDtype(float32, scale=True)"]["max"] == 1.0
    assert rows["ToPureTensor()"]["type"] == "Tensor"
    assert rows["ToImage()"]["type"] == "Image"


def test_whitening_gives_identity_covariance():
    out = topic.whitening()
    assert torch.allclose(out["covariance after"], torch.eye(16), atol=1e-3)


def test_mask_must_be_wrapped_to_follow_the_image():
    wrapped = topic.joint_image_mask(seed=1)
    plain = topic.joint_image_mask(seed=1, wrap_mask=False)
    assert wrapped["mask pixels whose image color matches"] > 0.9
    assert plain["mask pixels whose image color matches"] < 0.3
    # Nearest resampling keeps the label set: no in-between values appear.
    assert set(wrapped["mask values after"]) <= {0, 1, 2, 3}


def test_every_class_equals_its_functional():
    out = topic.functional_equivalents(angle=45, brightness=0.7)
    assert all(row["identical"] for row in out["rows"])
    (x0, _, x1, _), (fx0, _, fx1, _) = out["box before -> after horizontal_flip"]
    assert fx0 == pytest.approx(64 - x1) and fx1 == pytest.approx(64 - x0)
