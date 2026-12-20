"""Conversions between PIL, uint8 and float

From torch-tour torchvision/01, Transforms v2: geometry and color. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t01_transforms.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchvision.transforms.v2 as v2
import torchvision.transforms.v2.functional as F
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


def conversions(size: int = 32) -> dict[str, Any]:
    """The conversion transforms, and what each one does to type, dtype and range.

    The classic bug is feeding uint8 values 0..255 to a model trained on floats in
    0..1: `ToDtype(torch.float32)` alone only casts, `scale=True` also divides by
    255. `ToTensor` (deprecated) did both; v2 splits it into `ToImage` + `ToDtype`.
    """
    img = scene(size)["image"]
    pil = v2.ToPILImage()(img)
    steps = {
        "PIL image": pil,
        "PILToTensor()": v2.PILToTensor()(pil),
        "ToImage()": v2.ToImage()(pil),
        "ToDtype(float32)": v2.ToDtype(torch.float32)(v2.ToImage()(pil)),
        "ToDtype(float32, scale=True)": v2.ToDtype(torch.float32, scale=True)(v2.ToImage()(pil)),
        "ToPureTensor()": v2.ToPureTensor()(v2.ToImage()(pil)),
    }
    rows = []
    for name, value in steps.items():
        if isinstance(value, torch.Tensor):
            row = {
                "step": name,
                "type": type(value).__name__,
                "dtype": str(value.dtype).replace("torch.", ""),
                "shape": str(tuple(value.shape)),
                "min": float(value.min()),
                "max": float(value.max()),
            }
        else:
            row = {
                "step": name,
                "type": type(value).__name__,
                "dtype": value.mode,
                "shape": f"size={value.size}",
                "min": None,
                "max": None,
            }
        rows.append(row)

    # Normalize after scaling: per-channel mean 0, std 1 for these statistics.
    scaled = steps["ToDtype(float32, scale=True)"]
    mean = scaled.mean(dim=(1, 2)).tolist()
    std = scaled.std(dim=(1, 2)).tolist()
    normalized = v2.Normalize(mean, std)(scaled)
    back = v2.ToPILImage()(v2.ToDtype(torch.uint8, scale=True)(scaled))
    # The functional forms do the same; a ToDtype dict casts per type and leaves
    # masks alone (None), which a single dtype would also convert.
    per_type = v2.ToDtype({tv_tensors.Image: torch.float32, "others": None}, scale=True)
    img_f, mask = per_type(img, tv_tensors.Mask(torch.ones(size, size, dtype=torch.uint8)))
    return {
        "rows": rows,
        "normalized channel means": [round(v, 4) for v in normalized.mean(dim=(1, 2)).tolist()],
        "normalized channel stds": [round(v, 4) for v in normalized.std(dim=(1, 2)).tolist()],
        "uint8 -> float -> uint8 -> PIL round trip is exact": v2.PILToTensor()(back).equal(img),
        "functional to_image/to_dtype equal the classes": bool(
            F.to_dtype(F.to_image(pil), torch.float32, scale=True).equal(scaled)
            and F.pil_to_tensor(F.to_pil_image(img)).equal(img)
        ),
        "ToDtype dict: image dtype, mask dtype": (str(img_f.dtype), str(mask.dtype)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(conversions())
