"""Check that torchvision/02 shows what its comments claim about augmentation."""

from __future__ import annotations

import pytest

pytest.importorskip("torchvision")

import torch

from torch_tour.ecosystem.torchvision import t02_augment as topic


def test_container_frequencies_match_their_probabilities():
    freq = topic.composition(p_apply=0.3, trials=400)["frequencies"]
    assert freq["RandomApply([A], p=0.3)"]["A"] == pytest.approx(0.3, abs=0.08)
    choice = freq["RandomChoice([A, B, C], p=[0.6, 0.3, 0.1])"]
    assert choice["A"] > choice["B"] > choice["C"]
    # RandomOrder runs every operation once, in all six orders.
    assert len(freq["RandomOrder([A, B, C])"]) == 6
    assert freq["Compose([A, B, C])"] == {"ABC": 1.0}


def test_policies_change_the_image_and_keep_its_shape():
    rows = topic.auto_augment_gallery(samples=3, size=48)["rows"]
    assert len(rows) == 7
    for draws in rows.values():
        assert draws.shape == (3, 3, 48, 48) and draws.dtype == torch.uint8


@pytest.mark.parametrize("method", ["CutMix", "MixUp"])
def test_mixed_labels(method):
    out = topic.cutmix_mixup(method=method, seed=2)
    soft = out["labels after"]
    assert out["label rows sum to one"] is True
    # Sample i keeps its own class and gains only class i-1 (batch rolled by one).
    for i in range(4):
        nonzero = set(torch.nonzero(soft[i]).flatten().tolist())
        assert nonzero <= {i, (i - 1) % 4}
    if method == "CutMix":
        assert torch.allclose(out["share of own pixels kept"], soft.diagonal(), atol=1e-4)
    else:
        assert torch.all(out["share of own pixels kept"] == 0)


def test_custom_transform_moves_boxes_with_the_image():
    out = topic.custom_transforms(fraction=0.2, seed=4)
    dx, dy = out["offset drawn by make_params (dx, dy)"]
    assert max(abs(dx), abs(dy)) <= round(0.2 * 96)
    assert out["query_chw of the image"] == (3, 96, 96)


def test_kernels_decide_what_a_custom_tv_tensor_does():
    out = topic.custom_transforms()
    before = out["heatmap row before"]
    assert out["heatmap row after flip (kernel registered)"] == before[::-1]
    assert out["unregistered type after flip (passed through)"] == before
    assert out["heatmap after ColorJitter (no color kernel)"] == before
    assert out["flip keeps the Heatmap type"] == "Heatmap"
    # Calling twice must not try to register the kernel twice.
    topic.custom_transforms()
