"""Clamping and sanitizing boxes and keypoints

From torch-tour torchvision/03, TVTensors: boxes, masks, keypoints and video. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t03_tv_tensors.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchvision.transforms.v2 as v2
import torchvision.transforms.v2.functional as F
import torchvision.tv_tensors as tv_tensors


def clamp_and_sanitize(shift: int = 24, clamping_mode: str = "soft") -> dict[str, Any]:
    """Push objects past the right edge, then compare what each clean-up step does.

    A box's `clamping_mode` ("soft" by default, "hard", or None) decides whether
    transforms clamp it automatically. Clamp keeps a partly visible object as a
    smaller box; Sanitize removes boxes that are degenerate or reach outside the
    image (and the matching labels), and keypoints outside the image.
    """
    canvas = (64, 64)
    mode = None if clamping_mode == "None" else clamping_mode
    boxes = tv_tensors.BoundingBoxes(
        [[4, 8, 20, 24], [30, 30, 50, 44], [44, 4, 60, 20]],
        format="XYXY",
        canvas_size=canvas,
        clamping_mode=mode,
    )
    points = tv_tensors.KeyPoints([[10, 10], [40, 36], [52, 12]], canvas_size=canvas)
    labels = torch.tensor([1, 2, 3])
    # The affine kernel for boxes applies the box's clamping_mode itself, so the
    # result already depends on the mode before any explicit clamp step.
    moved = F.affine(boxes, angle=0.0, translate=[shift, 0], scale=1.0, shear=[0.0, 0.0])
    moved_points = F.affine(points, angle=0.0, translate=[shift, 0], scale=1.0, shear=[0.0, 0.0])
    sanitized = v2.SanitizeBoundingBoxes()({"boxes": moved, "labels": labels})
    kept_boxes, valid = F.sanitize_bounding_boxes(moved, min_size=1.0)
    kept_points, valid_points = F.sanitize_keypoints(moved_points)
    return {
        "boxes before": boxes.tolist(),
        f"after shifting right by {shift} (clamping_mode={mode})": moved.tolist(),
        'ClampBoundingBoxes("hard")': v2.ClampBoundingBoxes("hard")(moved).tolist(),
        "F.clamp_bounding_boxes (box's own mode)": F.clamp_bounding_boxes(moved).tolist(),
        "SanitizeBoundingBoxes: boxes": sanitized["boxes"].tolist(),
        "SanitizeBoundingBoxes: labels": sanitized["labels"].tolist(),
        "F.sanitize_bounding_boxes valid mask": valid.tolist(),
        "keypoints after shift": moved_points.tolist(),
        "ClampKeyPoints / F.clamp_keypoints": F.clamp_keypoints(moved_points).tolist(),
        "SanitizeKeyPoints": v2.SanitizeKeyPoints()(moved_points).tolist(),
        "F.sanitize_keypoints valid mask": valid_points.tolist(),
        "boxes kept by F.sanitize_bounding_boxes": len(kept_boxes),
        "keypoints kept": len(kept_points),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(clamp_and_sanitize())
