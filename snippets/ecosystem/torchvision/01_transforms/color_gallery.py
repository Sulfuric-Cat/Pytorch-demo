"""Color and photometric transforms

From torch-tour torchvision/01, Transforms v2: geometry and color. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t01_transforms.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import torch
import torchvision.transforms.v2 as v2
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


def _odd(n: float) -> int:
    k = max(1, int(n))
    return k if k % 2 else k + 1


def _color(s: float) -> dict[str, Callable[[], Any]]:
    """Each color transform with its main parameter scaled by strength `s` in [0, 1]."""
    to_float = v2.ToDtype(torch.float32, scale=True)
    to_uint8 = v2.ToDtype(torch.uint8, scale=True)
    return {
        f"ColorJitter({s:.2f}, hue {0.5 * s:.2f})": lambda: v2.ColorJitter(
            brightness=s, contrast=s, saturation=s, hue=0.5 * s
        ),
        "RandomPhotometricDistort(p=1)": lambda: v2.RandomPhotometricDistort(
            brightness=(1 - 0.5 * s, 1 + 0.5 * s),
            contrast=(1 - 0.5 * s, 1 + 0.5 * s),
            saturation=(1 - s, 1 + s),
            hue=(-0.25 * s, 0.25 * s),
            p=1.0,
        ),
        f"GaussianBlur(k={_odd(1 + 20 * s)}, σ={0.1 + 4 * s:.1f})": lambda: v2.GaussianBlur(
            _odd(1 + 20 * s), sigma=0.1 + 4 * s
        ),
        f"GaussianNoise(σ={0.3 * s:.2f}) on float": lambda: v2.Compose(
            [to_float, v2.GaussianNoise(sigma=0.3 * s), to_uint8]
        ),
        f"JPEG(quality={max(1, round(100 * (1 - s)))})": lambda: v2.JPEG(
            max(1, round(100 * (1 - s)))
        ),
        f"RandomPosterize(bits={8 - round(7 * s)})": lambda: v2.RandomPosterize(
            8 - round(7 * s), p=1.0
        ),
        f"RandomSolarize(threshold={round(255 * (1 - s))})": lambda: v2.RandomSolarize(
            round(255 * (1 - s)), p=1.0
        ),
        f"RandomAdjustSharpness({1 + 15 * s:.0f})": lambda: v2.RandomAdjustSharpness(
            1 + 15 * s, p=1.0
        ),
        "Grayscale(3)": lambda: v2.Grayscale(num_output_channels=3),
        "RandomGrayscale(p=1)": lambda: v2.RandomGrayscale(p=1.0),
        "RandomChannelPermutation": lambda: v2.RandomChannelPermutation(),
        "RandomInvert(p=1)": lambda: v2.RandomInvert(p=1.0),
        "RandomAutocontrast(p=1)": lambda: v2.RandomAutocontrast(p=1.0),
        "RandomEqualize(p=1)": lambda: v2.RandomEqualize(p=1.0),
        "Grayscale(1) then RGB()": lambda: v2.Compose([v2.Grayscale(1), v2.RGB()]),
    }


def color_gallery(strength: float = 0.5, seed: int = 0, size: int = 128) -> dict[str, Any]:
    """Every v2 color transform applied to the same picture.

    The transforms that only flip a coin (`RandomInvert`, `RandomEqualize`, ...)
    get `p=1` so the effect is always visible. Autocontrast and equalize change
    little on a picture that already spans the full range, which is the point:
    they stretch histograms, they do not invent contrast.
    """
    img = scene(size)["image"]
    images: dict[str, Any] = {"original": img}
    with seeded(seed), warnings.catch_warnings():
        # JPEG encodes and decodes through torchvision.io, whose deprecation
        # warning is about calling torchvision.io directly, not about v2.JPEG.
        warnings.filterwarnings("ignore", category=DeprecationWarning, module="torchvision.io")
        for name, build in _color(strength).items():
            images[name] = build()(img)
    return {
        "images": images,
        "channels": {k: int(v.shape[-3]) for k, v in images.items()},
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(color_gallery())
