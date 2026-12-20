"""Rotation: axis-aligned boxes grow, rotated boxes stay tight

From torch-tour torchvision/03, TVTensors: boxes, masks, keypoints and video. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t03_tv_tensors.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchvision.transforms.v2 as v2
import torchvision.transforms.v2.functional as F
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


def rotated_boxes(angle: float = 35.0) -> dict[str, Any]:
    """Rotate the scene with XYXY boxes and with rotated CXCYWHR boxes (beta).

    An axis-aligned box cannot represent a tilted object, so after a rotation it
    becomes the box around the rotated corners, and gains background area. A
    rotated box keeps its width and height and just turns.
    """
    sample = _sample(128)
    axis = sample["boxes"]
    xyxy = axis.as_subclass(torch.Tensor)
    as_rotated = torch.cat(
        [(xyxy[:, :2] + xyxy[:, 2:]) / 2, xyxy[:, 2:] - xyxy[:, :2], torch.zeros(len(xyxy), 1)],
        dim=1,
    )
    rotated = tv_tensors.BoundingBoxes(as_rotated, format="CXCYWHR", canvas_size=(128, 128))
    rot = v2.RandomRotation((angle, angle))
    img, axis_out, rotated_out = rot(sample["image"], axis, rotated)
    corners = F.convert_bounding_box_format(rotated_out, new_format="XYXYXYXY")
    drawn_axis = utils.draw_bounding_boxes(img, axis_out, colors="#E69F00", width=2)
    drawn_rot = utils.draw_bounding_boxes(img, corners, colors="white", width=2)
    area_axis = ((axis_out[:, 2] - axis_out[:, 0]) * (axis_out[:, 3] - axis_out[:, 1])).sum()
    area_rot = (rotated_out[:, 2] * rotated_out[:, 3]).sum()
    return {
        "axis-aligned (XYXY)": drawn_axis,
        "rotated (CXCYWHR)": drawn_rot,
        "total box area before": float((as_rotated[:, 2] * as_rotated[:, 3]).sum()),
        "total area, axis-aligned after": float(area_axis),
        "total area, rotated after": float(area_rot),
        "rotated angles after": rotated_out[:, 4].tolist(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(rotated_boxes())
