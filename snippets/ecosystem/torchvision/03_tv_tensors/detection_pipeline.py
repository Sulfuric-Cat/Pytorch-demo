"""A detection pipeline keeps boxes, masks and keypoints in sync

From torch-tour torchvision/03, TVTensors: boxes, masks, keypoints and video. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t03_tv_tensors.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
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


_COLORS = ["#E69F00", "#56B4E9", "#F0E442", "#FFFFFF", "#CC79A7"]


def _draw(sample: dict[str, Any]) -> torch.Tensor:
    """Image with masks, boxes and keypoints drawn on top, for before/after views."""
    out = sample["image"]
    if "masks" in sample and len(sample["masks"]):
        out = utils.draw_segmentation_masks(
            out, sample["masks"].bool(), alpha=0.35, colors=_COLORS[: len(sample["masks"])]
        )
    if len(sample["boxes"]):
        out = utils.draw_bounding_boxes(out, sample["boxes"], colors="white", width=2)
    if "keypoints" in sample and sample["keypoints"].numel():
        out = utils.draw_keypoints(
            out, sample["keypoints"].reshape(1, -1, 2), colors="black", radius=3
        )
    return out


def _sample(size: int = 128) -> dict[str, Any]:
    sc = scene(size)
    canvas = (size, size)
    return {
        "image": sc["image"],
        "boxes": tv_tensors.BoundingBoxes(sc["boxes"], format="XYXY", canvas_size=canvas),
        "masks": sc["masks"],
        "labels": sc["labels"],
        "keypoints": tv_tensors.KeyPoints(sc["keypoints"], canvas_size=canvas),
    }


def detection_pipeline(crop: str = "RandomIoUCrop", seed: int = 0) -> dict[str, Any]:
    """The SSD-style recipe applied to a whole sample dictionary.

    Transforms accept any nesting of dicts, lists and tuples and find the
    TVTensors inside. RandomIoUCrop picks a crop that overlaps the boxes by at
    least a sampled IoU, and zeroes every box whose centre falls outside the crop
    (even if part of the object is still visible); SanitizeBoundingBoxes then
    removes those degenerate boxes and, with them, their labels and masks.
    """
    sample = _sample()
    crops = {
        "RandomIoUCrop": [v2.RandomIoUCrop()],
        "RandomZoomOut": [
            v2.RandomZoomOut(
                fill={tv_tensors.Image: (128, 128, 128), "others": 0}, side_range=(1.0, 2.5), p=1.0
            )
        ],
        "RandomZoomOut + RandomIoUCrop": [
            v2.RandomZoomOut(fill=0, side_range=(1.0, 2.5), p=1.0),
            v2.RandomIoUCrop(),
        ],
    }
    pipeline = v2.Compose(
        [
            v2.RandomPhotometricDistort(p=1.0),
            *crops[crop],
            v2.RandomHorizontalFlip(p=0.5),
            v2.Resize((128, 128)),
            # Clamp first, so partly visible objects are cut to the image rather
            # than dropped; then drop what is left too small.
            v2.ClampBoundingBoxes("soft"),
            v2.SanitizeBoundingBoxes(min_size=3),
            v2.ClampKeyPoints(),
        ]
    )
    with seeded(seed):
        out = pipeline({**sample, "masks": tv_tensors.Mask(sample["masks"])})
    # get_bounding_boxes / get_keypoints find the one BoundingBoxes / KeyPoints
    # object in any structure; custom transforms use them in make_params.
    flat = list(out.values())
    return {
        "before": _draw(sample),
        "after": _draw(out),
        "labels before": sample["labels"].tolist(),
        "labels after": out["labels"].tolist(),
        "boxes after": [[round(v, 1) for v in b] for b in v2.get_bounding_boxes(flat).tolist()],
        "masks after": int(out["masks"].shape[0]),
        "keypoints after": v2.get_keypoints(flat).tolist(),
        "image size after": tuple(out["image"].shape[-2:]),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(detection_pipeline())
