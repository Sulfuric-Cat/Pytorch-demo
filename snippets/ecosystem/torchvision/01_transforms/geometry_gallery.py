"""Geometry transforms

From torch-tour torchvision/01, Transforms v2: geometry and color. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t01_transforms.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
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


def _geometry(s: float, size: int) -> dict[str, Callable[[], Any]]:
    """Each geometry transform with its main parameter scaled by strength `s` in [0, 1]."""
    small = max(8, round(size * (1 - 0.75 * s)))
    crop = max(8, round(size * (1 - 0.6 * s)))
    return {
        f"Resize({small})": lambda: v2.Resize(small),
        f"RandomResize({small}, {size})": lambda: v2.RandomResize(small, size + 1),
        f"RandomShortestSize([{small}, {size}])": lambda: v2.RandomShortestSize([small, size]),
        f"ScaleJitter(scale {1 - 0.9 * s:.2f}..1)": lambda: v2.ScaleJitter(
            (size, size), scale_range=(1 - 0.9 * s, 1.0)
        ),
        f"RandomResizedCrop(scale {1 - 0.92 * s:.2f}..1)": lambda: v2.RandomResizedCrop(
            size, scale=(1 - 0.92 * s, 1.0)
        ),
        f"RandomCrop({crop}, pad 8)": lambda: v2.RandomCrop(crop, padding=8, fill=128),
        f"CenterCrop({crop})": lambda: v2.CenterCrop(crop),
        f"Pad({round(32 * s)}, reflect)": lambda: v2.Pad(round(32 * s), padding_mode="reflect"),
        f"RandomRotation(±{180 * s:.0f}°)": lambda: v2.RandomRotation(180 * s),
        f"RandomAffine(±{30 * s:.0f}°, shear {25 * s:.0f})": lambda: v2.RandomAffine(
            degrees=30 * s,
            translate=(0.2 * s, 0.2 * s),
            scale=(1 - 0.3 * s, 1 + 0.3 * s),
            shear=25 * s,
        ),
        f"RandomPerspective({0.8 * s:.2f})": lambda: v2.RandomPerspective(0.8 * s, p=1.0),
        f"ElasticTransform(alpha {150 * s:.0f})": lambda: v2.ElasticTransform(alpha=150 * s),
        "RandomHorizontalFlip(p=1)": lambda: v2.RandomHorizontalFlip(p=1.0),
        "RandomVerticalFlip(p=1)": lambda: v2.RandomVerticalFlip(p=1.0),
        f"FiveCrop({crop}) [0 of 5]": lambda: v2.FiveCrop(crop),
        f"TenCrop({crop}) [5 of 10]": lambda: v2.TenCrop(crop),
    }


def geometry_gallery(strength: float = 0.5, seed: int = 0, size: int = 128) -> dict[str, Any]:
    """Every v2 geometry transform applied to the same picture.

    `strength` scales each transform's main parameter from "no change" (0) to
    "strong" (1), so one slider shows what every knob does. The output sizes are
    reported because the grid draws every result at the same size, which hides
    that Resize and the crops change the pixel count.
    """
    img = scene(size)["image"]
    images, sizes = {"original": img}, {"original": tuple(img.shape[-2:])}
    with seeded(seed):
        for name, build in _geometry(strength, size).items():
            out = build()(img)
            # FiveCrop and TenCrop return a tuple of crops (corners, centre and,
            # for TenCrop, the flipped five). Batch them with torch.stack.
            if isinstance(out, tuple):
                out = out[0] if "FiveCrop" in name else out[5]
            images[name] = out
            sizes[name] = tuple(out.shape[-2:])
    return {"images": images, "sizes": sizes}


if __name__ == "__main__":
    from pprint import pprint

    pprint(geometry_gallery())
