"""IoU variants and their losses

From torch-tour torchvision/07, Operators: NMS, RoI, boxes, losses and layers. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t07_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchvision.ops as ops


def iou_variants(steps: int = 81, height_ratio: float = 1.0) -> dict[str, Any]:
    """Slide box B horizontally across box A and measure four overlap scores.

    IoU is zero for every non-overlapping pair, so it gives no gradient to a
    prediction that misses. GIoU subtracts the empty part of the enclosing box,
    DIoU the normalised centre distance, and CIoU also an aspect-ratio term; all
    three keep falling as the boxes move apart, which is why they make better
    regression losses (`*_loss` = 1 - score).
    """
    # The pairwise functions return an (N, M) matrix for N and M boxes; the
    # losses instead compare boxes1[i] with boxes2[i], hence expand_as below.
    a = torch.tensor([[40.0, 40.0, 80.0, 80.0]])
    h = 40 * height_ratio
    offsets = torch.linspace(-80, 80, steps)
    b = torch.stack(
        [40 + offsets, 60 - h / 2 + 0 * offsets, 80 + offsets, 60 + h / 2 + 0 * offsets], dim=1
    )
    scores = {
        "IoU": ops.box_iou(a, b)[0],
        "GIoU": ops.generalized_box_iou(a, b)[0],
        "DIoU": ops.distance_box_iou(a, b)[0],
        "CIoU": ops.complete_box_iou(a, b)[0],
    }
    expanded = a.expand_as(b)
    losses = {
        "GIoU loss": ops.generalized_box_iou_loss(expanded, b),
        "DIoU loss": ops.distance_box_iou_loss(expanded, b),
        "CIoU loss": ops.complete_box_iou_loss(expanded, b),
    }
    return {
        "offsets": offsets,
        "scores": scores,
        "losses": losses,
        "loss equals 1 - score": all(
            torch.allclose(losses[f"{k} loss"], 1 - scores[k], atol=1e-5)
            for k in ("GIoU", "DIoU", "CIoU")
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(iou_variants())
