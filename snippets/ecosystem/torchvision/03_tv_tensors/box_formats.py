"""Bounding-box formats, including rotated boxes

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


def box_formats(angle: float = 30.0) -> dict[str, Any]:
    """One box written in every `BoundingBoxFormat`, converted back and forth.

    XYXY (corners), XYWH (corner and size) and CXCYWH (centre and size) describe
    the same axis-aligned box. The rotated formats (beta) add an angle in degrees,
    counter-clockwise, or list all four corners (XYXYXYXY). Conversion between
    rotated and axis-aligned formats raises, because it would lose information.
    """
    canvas = (96, 96)
    axis = tv_tensors.BoundingBoxes([[24.0, 30.0, 72.0, 62.0]], format="XYXY", canvas_size=canvas)
    rows = []
    for fmt in ("XYXY", "XYWH", "CXCYWH"):
        converted = v2.ConvertBoundingBoxFormat(fmt)(axis)
        rows.append(
            {
                "format": fmt,
                "values": [round(v, 2) for v in converted[0].tolist()],
                "back to XYXY equals": bool(
                    torch.allclose(
                        F.convert_bounding_box_format(converted, new_format="XYXY"), axis
                    )
                ),
            }
        )
    rotated = tv_tensors.BoundingBoxes(
        [[48.0, 46.0, 48.0, 32.0, angle]], format="CXCYWHR", canvas_size=canvas
    )
    for fmt in ("CXCYWHR", "XYWHR", "XYXYXYXY"):
        converted = F.convert_bounding_box_format(rotated, new_format=fmt)
        rows.append(
            {
                "format": f"{fmt} (rotated, beta)",
                "values": [round(v, 2) for v in converted[0].tolist()],
                "back to XYXY equals": None,
            }
        )
    try:
        F.convert_bounding_box_format(rotated, new_format="XYXY")
        error = "no error"
    except ValueError as err:
        error = str(err)
    image = torch.full((3, *canvas), 40, dtype=torch.uint8)
    # draw_bounding_boxes draws XYXY boxes; for rotated boxes give it the four
    # corners (XYXYXYXY) and it draws the polygon.
    corners = F.convert_bounding_box_format(rotated, new_format="XYXYXYXY")
    drawn = utils.draw_bounding_boxes(image, axis, colors="#E69F00", width=2)
    drawn = utils.draw_bounding_boxes(drawn, corners, colors="#56B4E9", width=2)
    return {
        "rows": rows,
        "all formats": [f.name for f in tv_tensors.BoundingBoxFormat],
        "rotated to XYXY": error,
        "drawing (orange XYXY, blue rotated)": drawn,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(box_formats())
