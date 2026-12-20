"""Segmentation masks

From torch-tour torchvision/08, Drawing and grid utilities. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t08_utils.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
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


def draw_masks(alpha: float = 0.6, from_label_map: bool = False) -> dict[str, Any]:
    """`draw_segmentation_masks` blends boolean masks (N, H, W) over an image.

    A semantic label map (H, W) of class indices is turned into one boolean mask
    per class with a comparison against `arange(num_classes)`; that is the usual
    way to draw a segmentation model's argmax.
    """
    sc = scene(128)
    if from_label_map:
        label_map = (sc["masks"].long() * torch.tensor([1, 2, 3]).view(3, 1, 1)).amax(0)
        # Broadcasting (3, 1, 1) against (H, W) gives (3, H, W): one mask per class 1..3.
        masks = label_map == torch.arange(1, 4).view(3, 1, 1)
    else:
        masks = sc["masks"]
    drawn = utils.draw_segmentation_masks(
        sc["image"], masks, alpha=alpha, colors=["#56B4E9", "#009E73", "#F0E442"]
    )
    return {"drawn": drawn, "mask shape": tuple(masks.shape), "mask dtype": str(masks.dtype)}


if __name__ == "__main__":
    from pprint import pprint

    pprint(draw_masks())
