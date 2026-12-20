"""Semantic segmentation outputs

From torch-tour torchvision/05, Detection, segmentation and keypoint models. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t05_detection_segmentation.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import torch
import torch.nn.functional as nnf
import torchvision.models.segmentation as segmentation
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


@contextlib.contextmanager
def seeded(seed: int) -> Iterator[None]:
    """Seed torch's global generator for a block, then restore it.

    v2 transforms draw their random parameters from the global generator and
    take no `generator` argument. `fork_rng` saves and restores its state, so a
    demo is reproducible without changing randomness for anything else.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        yield


def segmentation_io(
    model: str = "lraspp_mobilenet_v3_large", aux_loss: bool = False, size: int = 128
) -> dict[str, Any]:
    """Segmentation models return a dict: "out" and, with aux_loss, "aux".

    The logits have one channel per class at the input resolution (the models
    upsample internally). Unlike detectors they compute no loss: use
    cross-entropy against an integer label map, adding 0.5 times the aux loss
    as the reference training recipe does. LRASPP has no auxiliary head.
    """
    kwargs: dict[str, Any] = {"weights": None, "weights_backbone": None, "num_classes": 4}
    # LRASPP's builder rejects aux_loss, so it is only passed to FCN and DeepLabV3.
    if not model.startswith("lraspp"):
        kwargs["aux_loss"] = aux_loss
    with seeded(0):
        net = segmentation.__dict__[model](**kwargs).eval()
    sc = scene(size)
    x = (sc["image"].float() / 255).unsqueeze(0)
    labels = (sc["masks"].long() * torch.tensor([1, 2, 3]).view(3, 1, 1)).amax(0, keepdim=True)
    with torch.inference_mode():
        out = net(x)
    loss = nnf.cross_entropy(out["out"], labels)
    if "aux" in out:
        loss = loss + 0.5 * nnf.cross_entropy(out["aux"], labels)
    return {
        "output keys": list(out),
        "shapes": {k: str(tuple(v.shape)) for k, v in out.items()},
        "loss on the scene labels": round(float(loss), 4),
        "label map": labels[0],
        "predicted classes (random weights)": out["out"].argmax(1)[0],
        "parameters": sum(p.numel() for p in net.parameters()),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(segmentation_io())
