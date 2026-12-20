"""Non-maximum suppression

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


def _candidates(seed: int, per_object: int = 6) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Jittered copies of the scene's boxes, as a detector's raw output would look.

    A detector proposes many overlapping boxes per object. The last object gets
    an extra cluster labelled with another class at the same place, which is
    where plain NMS and per-class NMS disagree.
    """
    g = torch.Generator().manual_seed(seed)
    truth = scene(128)["boxes"]
    labels = torch.tensor([0, 1, 2, 3])
    centres = torch.cat([truth, truth[2:]])
    boxes, scores, classes = [], [], []
    for box, label in zip(centres, labels, strict=True):
        size = (box[2:] - box[:2]).repeat(2)
        jitter = 0.1 * size * torch.randn(per_object, 4, generator=g)
        boxes.append(box + jitter)
        scores.append(torch.rand(per_object, generator=g) * 0.5 + 0.4)
        classes.append(torch.full((per_object,), int(label)))
    boxes = torch.cat(boxes)
    # Repair any box whose corners swapped under the jitter.
    boxes = torch.cat(
        [torch.minimum(boxes[:, :2], boxes[:, 2:]), torch.maximum(boxes[:, :2], boxes[:, 2:])],
        dim=1,
    )
    return boxes, torch.cat(scores), torch.cat(classes)


def nms_demo(iou_threshold: float = 0.5, seed: int = 0) -> dict[str, Any]:
    """Keep the best box of each cluster and drop the boxes overlapping it.

    `nms` processes boxes in descending score order and discards any box whose
    IoU with an already kept box exceeds the threshold. `batched_nms` does the
    same per class (`idxs`), so a box can only suppress boxes of its own class:
    the two overlapping clusters of different classes both survive.
    """
    boxes, scores, classes = _candidates(seed)
    # nms returns indices into the input, best first, not a boolean mask.
    kept = ops.nms(boxes, scores, iou_threshold)
    kept_per_class = ops.batched_nms(boxes, scores, classes, iou_threshold)
    suppressed = torch.ones(len(boxes), dtype=torch.bool)
    suppressed[kept] = False
    return {
        "boxes": boxes,
        "scores": scores,
        "kept by nms": boxes[kept],
        "kept by batched_nms": boxes[kept_per_class],
        "suppressed by nms": boxes[suppressed],
        "candidates": len(boxes),
        "kept (nms)": len(kept),
        "kept (batched_nms)": len(kept_per_class),
        "kept indices are sorted by score": bool(torch.all(scores[kept][:-1] >= scores[kept][1:])),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(nms_demo())
