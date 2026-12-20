"""The TVTensor types and when they stay TVTensors

From torch-tour torchvision/03, TVTensors: boxes, masks, keypoints and video. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t03_tv_tensors.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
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


def tv_tensor_basics() -> dict[str, Any]:
    """Create each TVTensor and watch which operations keep the subclass.

    Most tensor operations return a plain `torch.Tensor`, on purpose: `boxes * 2`
    has no reliable canvas size any more, so the metadata cannot be trusted.
    `wrap(..., like=...)` re-attaches it when you know it is right, and
    `set_return_type("TVTensor")` keeps the subclass inside a block.
    """
    sc = scene(64)
    canvas = (64, 64)
    objects = {
        "Image": tv_tensors.Image(sc["image"]),
        "Video": tv_tensors.Video(torch.zeros(4, 3, 8, 8, dtype=torch.uint8)),
        "Mask": tv_tensors.Mask(sc["masks"]),
        "BoundingBoxes": tv_tensors.BoundingBoxes(sc["boxes"], format="XYXY", canvas_size=canvas),
        "KeyPoints": tv_tensors.KeyPoints(sc["keypoints"], canvas_size=canvas),
        # A 2-D tensor becomes (1, H, W): Image always has a channel dimension.
        "Image from (H, W)": tv_tensors.Image(torch.zeros(5, 7)),
    }
    rows = []
    for name, t in objects.items():
        meta = {
            k: str(getattr(t, k))
            for k in ("format", "canvas_size", "clamping_mode")
            if hasattr(t, k)
        }
        rows.append(
            {
                "name": name,
                "class": type(t).__name__,
                "shape": str(tuple(t.shape)),
                "dtype": str(t.dtype).replace("torch.", ""),
                "is a TVTensor": isinstance(t, tv_tensors.TVTensor),
                "metadata": ", ".join(f"{k}={v}" for k, v in meta.items()),
            }
        )

    img, boxes = objects["Image"], objects["BoundingBoxes"]
    with tv_tensors.set_return_type("TVTensor"):
        kept = type(img + 1).__name__
    wrapped = tv_tensors.wrap(boxes.as_subclass(torch.Tensor) + 4, like=boxes)
    ops = {
        "img + 1": type(img + 1).__name__,
        "img + 1 inside set_return_type('TVTensor')": kept,
        "img.clone()": type(img.clone()).__name__,
        "img.to(torch.float32)": type(img.to(torch.float32)).__name__,
        "img.float()": type(img.float()).__name__,
        "boxes * 2": type(boxes * 2).__name__,
        "wrap(tensor, like=boxes)": f"{type(wrapped).__name__}, canvas_size={wrapped.canvas_size}",
    }
    return {"types": rows, "operations": ops}


if __name__ == "__main__":
    from pprint import pprint

    pprint(tv_tensor_basics())
