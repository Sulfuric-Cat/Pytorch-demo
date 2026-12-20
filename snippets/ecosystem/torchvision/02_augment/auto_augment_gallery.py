"""Automatic augmentation policies

From torch-tour torchvision/02, Augmentation policies, CutMix and MixUp, custom transforms. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t02_augment.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import torch
import torchvision.transforms.v2 as v2
import torchvision.transforms.v2.functional as F
import torchvision.tv_tensors as tv_tensors

# Colors of the three objects in the synthetic scene, and their class labels.
SHAPES = {"rectangle": (220, 40, 40), "disc": (240, 200, 30), "triangle": (150, 60, 200)}


def scene(size: int = 128) -> dict[str, Any]:
    """A synthetic RGB scene with three objects and everything a detector needs.

    Returns the uint8 image (3, size, size) as a `tv_tensors.Image`, one boolean
    mask per object as a `tv_tensors.Mask`, their XYXY boxes, labels 1 to 3 and
    the triangle's three corners as keypoints. A fine checkerboard in the top
    right corner makes resampling artefacts and warps easy to see. Built from
    torch ops only, so no file or download is needed; the other torchvision
    topics reuse it.
    """
    s = size
    ys, xs = torch.meshgrid(torch.arange(s), torch.arange(s), indexing="ij")
    yf, xf = ys.float() / (s - 1), xs.float() / (s - 1)
    image = torch.stack([40 + 60 * yf, 90 + 80 * yf, 160 + 80 * xf]).round()
    # Checkerboard of 2-pixel squares: the highest frequency that survives
    # resampling, so aliasing shows up here first.
    q = s // 8
    board = ((ys // 2 + xs // 2) % 2 == 0) & (ys < 3 * q) & (xs >= 5 * q)
    image[:, board] = 255.0
    image[:, (ys < 3 * q) & (xs >= 5 * q) & ~board] = 20.0

    rect = (ys >= int(4.5 * q)) & (ys < int(7.2 * q)) & (xs >= int(0.6 * q)) & (xs < int(3.2 * q))
    cy, cx, r = 5.6 * q, 5.6 * q, 1.5 * q
    disc = (ys - cy) ** 2 + (xs - cx) ** 2 <= r**2
    # Triangle with corners (x, y): inside when on the same side of all three edges.
    corners = torch.tensor([[1.0 * q, 3.6 * q], [4.2 * q, 3.6 * q], [2.6 * q, 0.6 * q]])
    inside = torch.ones(s, s, dtype=torch.bool)
    for i in range(3):
        (x0, y0), (x1, y1) = corners[i].tolist(), corners[(i + 1) % 3].tolist()
        inside &= (x1 - x0) * (ys - y0) - (y1 - y0) * (xs - x0) <= 0
    masks = torch.stack([rect, disc & ~rect, inside])
    for m, color in zip(masks, SHAPES.values(), strict=True):
        image[:, m] = torch.tensor(color, dtype=torch.float32).view(3, 1)

    boxes = []
    for m in masks:
        yy, xx = torch.nonzero(m, as_tuple=True)
        boxes.append([xx.min(), yy.min(), xx.max() + 1, yy.max() + 1])
    return {
        "image": tv_tensors.Image(image.to(torch.uint8)),
        "masks": tv_tensors.Mask(masks),
        "boxes": torch.tensor(boxes, dtype=torch.float32),
        "labels": torch.tensor([1, 2, 3]),
        "names": list(SHAPES),
        "keypoints": corners.unsqueeze(0),
    }


@contextlib.contextmanager
def seeded(seed: int) -> Iterator[None]:
    """Seed torch's global generator for a block, then restore it.

    v2 transforms draw their random parameters from the global generator and
    take no `generator` argument. `fork_rng` saves and restores its state, so a
    demo is reproducible without changing randomness for anything else.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        yield


def _policies(magnitude: int, severity: int) -> dict[str, Any]:
    return {
        "AutoAugment(IMAGENET)": v2.AutoAugment(v2.AutoAugmentPolicy.IMAGENET),
        "AutoAugment(CIFAR10)": v2.AutoAugment(v2.AutoAugmentPolicy.CIFAR10),
        "AutoAugment(SVHN)": v2.AutoAugment(v2.AutoAugmentPolicy.SVHN),
        f"RandAugment(2 ops, magnitude {magnitude})": v2.RandAugment(
            num_ops=2, magnitude=magnitude
        ),
        "TrivialAugmentWide": v2.TrivialAugmentWide(),
        f"AugMix(severity {severity})": v2.AugMix(severity=severity),
        "RandomErasing(p=1)": v2.RandomErasing(p=1.0, value=0.5),
    }


def auto_augment_gallery(
    magnitude: int = 9, severity: int = 3, samples: int = 5, seed: int = 0, size: int = 96
) -> dict[str, Any]:
    """Several draws from each policy on the same picture.

    AutoAugment replays sub-policies that were searched on ImageNet, CIFAR-10 or
    SVHN; RandAugment picks `num_ops` operations at one shared `magnitude` (out of
    `num_magnitude_bins`=31); TrivialAugmentWide picks one operation at a random
    magnitude and has no knobs; AugMix blends several augmentation chains with the
    original. RandomErasing (the "Augmentation" section) blanks a rectangle.
    """
    img = scene(size)["image"]
    rows = {}
    with seeded(seed):
        for name, transform in _policies(magnitude, severity).items():
            # RandomErasing needs a float image when value is a float in [0, 1].
            if name.startswith("RandomErasing"):
                as_float = F.to_dtype(img, torch.float32, scale=True)
                draws = [
                    F.to_dtype(transform(as_float), torch.uint8, scale=True) for _ in range(samples)
                ]
            else:
                draws = [transform(img) for _ in range(samples)]
            rows[name] = torch.stack(draws)
    return {"rows": rows, "policies": [p.value for p in v2.AutoAugmentPolicy]}


if __name__ == "__main__":
    from pprint import pprint

    pprint(auto_augment_gallery())
