"""Boxes with labels

From torch-tour torchvision/08, Drawing and grid utilities. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t08_utils.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from pathlib import Path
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


def font_path() -> str | None:
    """A TrueType font that ships with matplotlib, so `font_size` takes effect.

    Without a `font`, draw_bounding_boxes uses PIL's built-in bitmap font and
    ignores `font_size` with a warning. matplotlib is a dependency of the app
    and bundles DejaVu Sans on every platform.
    """
    try:
        from matplotlib import font_manager

        return font_manager.findfont("DejaVu Sans", fallback_to_default=True)
    except Exception:
        return None


def draw_boxes(width: int = 2, fill: bool = False, font_size: int = 12, fill_labels: bool = True):
    """`draw_bounding_boxes` on a uint8 (or float) image, one color per box.

    The function returns a new tensor and never modifies its input. Label text
    can have its own colors and a filled background, which keeps it readable on
    busy images; `fill=True` paints the box area half-transparent.
    """
    sc = scene(128)
    colors = [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in SHAPES.values()]
    drawn = utils.draw_bounding_boxes(
        sc["image"],
        sc["boxes"],
        labels=sc["names"],
        colors=colors,
        fill=fill,
        width=width,
        font=font_path(),
        font_size=font_size,
        label_colors="white",
        label_background_colors="black",
        fill_labels=fill_labels,
    )
    # Float images in [0, 1] are accepted too, and the result stays float.
    as_float = utils.draw_bounding_boxes(sc["image"].float() / 255, sc["boxes"], colors="white")
    return {
        "drawn": drawn,
        "input unchanged": bool(torch.equal(sc["image"], scene(128)["image"])),
        "dtype for a float input": str(as_float.dtype),
        "font": Path(font_path()).name if font_path() else "PIL default (font_size ignored)",
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(draw_boxes())
