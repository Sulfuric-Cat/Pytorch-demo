"""Box utilities

From torch-tour torchvision/07, Operators: NMS, RoI, boxes, losses and layers. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t07_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchvision.ops as ops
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


def box_utilities(min_size: float = 20.0) -> dict[str, Any]:
    """Convert, measure, clip and filter boxes, and get boxes from masks.

    Note the off-by-one in `masks_to_boxes`: it returns the coordinates of the
    last mask pixel (inclusive), while the XYXY convention elsewhere treats x2
    and y2 as the edge after the last pixel.
    """
    sc = scene(128)
    boxes = sc["boxes"]
    from_masks = ops.masks_to_boxes(sc["masks"])
    # Two boxes partly outside the 128 x 128 image, as a regression head can produce.
    outside = torch.tensor([[-10.0, 100.0, 40.0, 150.0], [120.0, -5.0, 140.0, 30.0]])
    every = torch.cat([boxes, outside])
    clipped = ops.clip_boxes_to_image(every, (128, 128))
    return {
        "XYXY": boxes.tolist(),
        "XYWH (box_convert)": ops.box_convert(boxes, "xyxy", "xywh").tolist(),
        "CXCYWH (box_convert)": ops.box_convert(boxes, "xyxy", "cxcywh").tolist(),
        "box_area": ops.box_area(boxes).tolist(),
        "masks_to_boxes": from_masks.tolist(),
        "masks_to_boxes + 1 on x2, y2 equals the scene boxes": bool(
            torch.equal(from_masks + torch.tensor([0, 0, 1, 1]), boxes)
        ),
        "clip_boxes_to_image (the last two stuck out)": clipped.tolist(),
        f"remove_small_boxes(min_size={min_size}) keeps indices": ops.remove_small_boxes(
            clipped, min_size
        ).tolist(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(box_utilities())
