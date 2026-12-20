"""RoI align and RoI pool

From torch-tour torchvision/07, Operators: NMS, RoI, boxes, losses and layers. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t07_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as nnf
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


def roi_pooling(output_size: int = 7, sampling_ratio: int = 2, aligned: bool = True) -> dict:
    """Cut a fixed-size feature patch out of the map for each box.

    `roi_pool` snaps the box to the feature grid and takes the maximum per bin,
    which shifts boxes by up to a pixel. `roi_align` samples bilinearly at exact
    positions (`sampling_ratio` points per bin side), and `aligned=True` adds
    the half-pixel shift that makes pixel centres line up. Boxes are given as
    (batch index, x1, y1, x2, y2) rows or as a list of per-image tensors.
    """
    sc = scene(128)
    features = (sc["image"].float() / 255).unsqueeze(0)
    boxes = [sc["boxes"]]
    align = ops.roi_align(
        features, boxes, output_size, sampling_ratio=sampling_ratio, aligned=aligned
    )
    pool = ops.roi_pool(features, boxes, output_size)
    # A feature map at stride 4 (as after a backbone's first stage): spatial_scale
    # maps image coordinates onto it.
    small = nnf.avg_pool2d(features, 4)
    align_small = ops.roi_align(
        small,
        boxes,
        output_size,
        spatial_scale=0.25,
        sampling_ratio=sampling_ratio,
        aligned=aligned,
    )
    rows = torch.cat([torch.zeros(3, 1), sc["boxes"]], dim=1)
    module = ops.RoIAlign(
        output_size, spatial_scale=1.0, sampling_ratio=sampling_ratio, aligned=aligned
    )
    return {
        "roi_align": align,
        "roi_pool": pool,
        "roi_align on the stride-4 map": align_small,
        "output shape (boxes, C, size, size)": tuple(align.shape),
        "RoIAlign module with (index, box) rows equals roi_align": bool(
            torch.allclose(module(features, rows), align)
        ),
        "RoIPool module equals roi_pool": bool(
            torch.equal(ops.RoIPool(output_size, 1.0)(features, rows), pool)
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(roi_pooling())
