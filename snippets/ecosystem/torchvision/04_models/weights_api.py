"""Weights enums: metadata and preprocessing

From torch-tour torchvision/04, Classification models and the weights API. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t04_models.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchvision.models as models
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


def weights_api(model: str = "resnet50") -> dict[str, Any]:
    """Read a model's weights enum: one member per pretrained checkpoint.

    The metadata says how accurate each checkpoint is, how many parameters and
    GFLOPS the model has and how big the file is, all without a download.
    `transforms()` returns the exact preprocessing used in training, which is
    the safest way to feed the model (wrong resize or normalisation costs
    accuracy silently).
    """
    enum = models.get_model_weights(model)
    rows = []
    for w in enum:
        metrics = next(iter(w.meta.get("_metrics", {}).values()), {})
        rows.append(
            {
                "member": str(w),
                "acc@1": metrics.get("acc@1"),
                "acc@5": metrics.get("acc@5"),
                "GFLOPS": w.meta.get("_ops"),
                "file MB": w.meta.get("_file_size"),
                "default": w == enum.DEFAULT,
            }
        )
    default = enum.DEFAULT
    preprocess = default.transforms()
    img = scene(160)["image"]
    # The preset accepts uint8 images and returns normalised float tensors.
    ready = preprocess(img)
    by_string = models.get_weight(f"{enum.__name__}.DEFAULT")
    return {
        "enum": enum.__name__,
        "checkpoints": rows,
        "DEFAULT": str(default),
        "get_weight('<Enum>.DEFAULT') is DEFAULT": by_string is default,
        "url": default.url,
        "num_params": default.meta["num_params"],
        "min_size": default.meta["min_size"],
        "categories": len(default.meta["categories"]),
        "first categories": default.meta["categories"][:5],
        "preprocessing": repr(preprocess),
        "input shape -> preprocessed shape": (tuple(img.shape), tuple(ready.shape)),
        "preprocessed mean, std": (round(float(ready.mean()), 3), round(float(ready.std()), 3)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(weights_api())
