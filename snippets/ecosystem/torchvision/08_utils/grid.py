"""Tiling a batch with make_grid

From torch-tour torchvision/08, Drawing and grid utilities. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t08_utils.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator
from typing import Any

import torch
import torchvision.transforms.v2 as v2
import torchvision.tv_tensors as tv_tensors
import torchvision.utils as utils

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


def _batch(n: int, seed: int) -> torch.Tensor:
    """Float images whose value ranges differ: what normalize and scale_each fix."""
    base = scene(64)["image"].float() / 255
    with seeded(seed):
        batch = torch.stack([v2.RandomRotation(180)(base) for _ in range(n)])
    # Image i spans [0, (i + 1) / n], so later images are brighter.
    scale = torch.arange(1, n + 1).float().view(n, 1, 1, 1) / n
    return batch * scale


def grid(
    nrow: int = 4,
    padding: int = 2,
    normalize: bool = False,
    scale_each: bool = False,
    pad_value: float = 1.0,
    n: int = 8,
) -> dict[str, Any]:
    """`make_grid` puts a (B, C, H, W) batch into one (C, H', W') image.

    `nrow` is the number of images per row. `normalize=True` min-max scales
    the values into [0, 1] (over the whole batch, or per image with
    `scale_each=True`), which matters for feature maps or normalised inputs
    that would otherwise be clipped when displayed.
    """
    batch = _batch(n, seed=0)
    tiled = utils.make_grid(
        batch,
        nrow=nrow,
        padding=padding,
        normalize=normalize,
        scale_each=scale_each,
        pad_value=pad_value,
    )
    # A short last row is padded with pad_value, so the height counts full rows.
    rows = math.ceil(n / nrow)
    return {
        "grid": tiled,
        "grid shape": tuple(tiled.shape),
        "expected (rows * (64 + pad) + pad)": (
            rows * (64 + padding) + padding,
            nrow * (64 + padding) + padding,
        ),
        "value range of the batch": (round(float(batch.min()), 3), round(float(batch.max()), 3)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(grid())
