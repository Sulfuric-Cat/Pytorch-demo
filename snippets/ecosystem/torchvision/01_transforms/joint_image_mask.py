"""One random draw for image and mask

From torch-tour torchvision/01, Transforms v2: geometry and color. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t01_transforms.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import torch
import torchvision.transforms.v2 as v2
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


def joint_image_mask(seed: int = 0, wrap_mask: bool = True, size: int = 128) -> dict[str, Any]:
    """A random pipeline applied to an image and its segmentation mask in one call.

    v2 draws the random parameters once per call and applies them to every input
    it recognises. The mask must be a `tv_tensors.Mask`: then it gets the same
    crop and flip but nearest-neighbour resampling, so labels stay integers. A
    plain tensor next to an `Image` is passed through unchanged, and silently
    falls out of sync.
    """
    sc = scene(size)
    # One integer label map: 0 background, 1..3 for the objects.
    label_map = (sc["masks"].int() * torch.tensor([1, 2, 3]).view(3, 1, 1)).amax(0)
    mask = tv_tensors.Mask(label_map) if wrap_mask else label_map
    pipeline = v2.Compose(
        [
            v2.RandomResizedCrop(size, scale=(0.3, 0.7), antialias=True),
            v2.RandomHorizontalFlip(p=1.0),
            v2.RandomRotation(30),
        ]
    )
    with seeded(seed):
        out_img, out_mask = pipeline(sc["image"], mask)

    # Alignment check: inside the mask of each object the image should still be
    # that object's color.
    agree, total = 0, 0
    for label, color in enumerate(SHAPES.values(), start=1):
        region = out_mask == label
        if region.any():
            pixels = out_img[:, region].float().T
            close = (pixels - torch.tensor(color, dtype=torch.float32)).abs().amax(1) < 40
            agree += int(close.sum())
            total += int(region.sum())
    return {
        "image before": sc["image"],
        "mask before": label_map,
        "image after": out_img,
        "mask after": out_mask.as_subclass(torch.Tensor),
        "mask type": type(out_mask).__name__,
        "mask values after": sorted(torch.unique(out_mask).tolist()),
        "mask pixels whose image color matches": round(agree / max(total, 1), 3),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(joint_image_mask())
