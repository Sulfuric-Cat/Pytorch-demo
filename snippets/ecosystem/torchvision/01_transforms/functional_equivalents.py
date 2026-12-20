"""Classes and functionals

From torch-tour torchvision/01, Transforms v2: geometry and color. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t01_transforms.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import math
import warnings
from collections.abc import Iterator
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


def functional_equivalents(angle: float = 30.0, brightness: float = 1.5) -> dict[str, Any]:
    """Each transform class with fixed parameters equals a call in `v2.functional`.

    The classes draw random parameters and then call the functional; use the
    functionals directly when the parameters must be chosen by you, for example
    the same crop for a stereo pair. Every functional dispatches on the input
    type, so `F.horizontal_flip` also flips boxes and keypoints correctly.
    """
    sc = scene(64)
    img = sc["image"]
    imgf = F.to_dtype(img, torch.float32, scale=True)
    a, b = angle, brightness
    pairs: dict[str, tuple[Any, Any]] = {
        "Resize(40) / resize": (v2.Resize(40)(img), F.resize(img, [40])),
        "CenterCrop(32) / center_crop": (v2.CenterCrop(32)(img), F.center_crop(img, [32])),
        "Pad(4) / pad": (v2.Pad(4)(img), F.pad(img, [4])),
        "RandomRotation((a, a)) / rotate": (v2.RandomRotation((a, a))(img), F.rotate(img, a)),
        "RandomAffine / affine": (
            v2.RandomAffine(degrees=(a, a))(img),
            F.affine(img, angle=a, translate=[0, 0], scale=1.0, shear=[0.0, 0.0]),
        ),
        "RandomHorizontalFlip(1) / horizontal_flip": (
            v2.RandomHorizontalFlip(1.0)(img),
            F.horizontal_flip(img),
        ),
        "RandomVerticalFlip(1) / vertical_flip": (
            v2.RandomVerticalFlip(1.0)(img),
            F.vertical_flip(img),
        ),
        "ColorJitter(brightness=(b, b)) / adjust_brightness": (
            v2.ColorJitter(brightness=(b, b))(img),
            F.adjust_brightness(img, b),
        ),
        "ColorJitter(contrast=(b, b)) / adjust_contrast": (
            v2.ColorJitter(contrast=(b, b))(img),
            F.adjust_contrast(img, b),
        ),
        "ColorJitter(saturation=(b, b)) / adjust_saturation": (
            v2.ColorJitter(saturation=(b, b))(img),
            F.adjust_saturation(img, b),
        ),
        "ColorJitter(hue=(0.1, 0.1)) / adjust_hue": (
            v2.ColorJitter(hue=(0.1, 0.1))(img),
            F.adjust_hue(img, 0.1),
        ),
        "RandomAdjustSharpness(b, p=1) / adjust_sharpness": (
            v2.RandomAdjustSharpness(b, p=1.0)(img),
            F.adjust_sharpness(img, b),
        ),
        "Grayscale(1) / rgb_to_grayscale": (v2.Grayscale(1)(img), F.rgb_to_grayscale(img)),
        "Grayscale(3) / to_grayscale(3)": (
            v2.Grayscale(3)(img),
            F.to_grayscale(img, num_output_channels=3),
        ),
        "RGB() / grayscale_to_rgb": (
            v2.RGB()(F.rgb_to_grayscale(img)),
            F.grayscale_to_rgb(F.rgb_to_grayscale(img)),
        ),
        "GaussianBlur(5, σ=(1.5, 1.5)) / gaussian_blur": (
            v2.GaussianBlur(5, sigma=(1.5, 1.5))(img),
            F.gaussian_blur(img, [5, 5], [1.5, 1.5]),
        ),
        "RandomInvert(1) / invert": (v2.RandomInvert(1.0)(img), F.invert(img)),
        "RandomPosterize(3, p=1) / posterize": (
            v2.RandomPosterize(3, p=1.0)(img),
            F.posterize(img, 3),
        ),
        "RandomSolarize(128, p=1) / solarize": (
            v2.RandomSolarize(128, p=1.0)(img),
            F.solarize(img, 128),
        ),
        "RandomAutocontrast(1) / autocontrast": (
            v2.RandomAutocontrast(1.0)(img),
            F.autocontrast(img),
        ),
        "RandomEqualize(1) / equalize": (v2.RandomEqualize(1.0)(img), F.equalize(img)),
        "Normalize / normalize": (
            v2.Normalize([0.5] * 3, [0.25] * 3)(imgf),
            F.normalize(imgf, [0.5] * 3, [0.25] * 3),
        ),
        "FiveCrop(24) / five_crop": (v2.FiveCrop(24)(img)[4], F.five_crop(img, [24])[4]),
        "TenCrop(24) / ten_crop": (v2.TenCrop(24)(img)[9], F.ten_crop(img, [24])[9]),
    }
    rows = [
        {"class / functional": k, "identical": bool(torch.equal(c, f))}
        for k, (c, f) in pairs.items()
    ]

    # Functionals with no single-class twin, or with parameters you would want
    # to choose yourself.
    with seeded(0), warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning, module="torchvision.io")
        extra = {
            "adjust_gamma(0.5)": F.adjust_gamma(img, 0.5),
            "permute_channels([2, 0, 1])": F.permute_channels(img, [2, 0, 1]),
            "crop(top=8, left=8, 32x32)": F.crop(img, 8, 8, 32, 32),
            "resized_crop(...) -> 64": F.resized_crop(img, 8, 8, 32, 32, [64, 64]),
            "perspective": F.perspective(
                img,
                startpoints=[[0, 0], [63, 0], [63, 63], [0, 63]],
                endpoints=[[8, 4], [56, 0], [63, 63], [0, 56]],
            ),
            "elastic (sine displacement)": F.elastic(img, _sine_displacement(64, 0.15)),
            "gaussian_noise(σ=0.1) on float": F.to_dtype(
                F.gaussian_noise(imgf, sigma=0.1), torch.uint8, scale=True
            ),
            "jpeg(quality=5)": F.jpeg(img, 5),
            "erase(16:40, 16:40)": F.erase(img, 16, 16, 24, 24, torch.zeros(3, 1, 1)),
        }

    # Dispatch: the same call does the right thing for each type.
    boxes = tv_tensors.BoundingBoxes(sc["boxes"][:1] / 2, format="XYXY", canvas_size=(64, 64))
    flipped = F.horizontal_flip(boxes)
    return {
        "rows": rows,
        "images": {"input": img} | extra,
        "box before -> after horizontal_flip": (boxes[0].tolist(), flipped[0].tolist()),
    }


def _sine_displacement(size: int, amplitude: float) -> torch.Tensor:
    # F.elastic takes a displacement field (1, H, W, 2) in normalised [-1, 1]
    # coordinates; ElasticTransform draws a smoothed random one instead.
    ys = torch.linspace(-1, 1, size)
    dx = amplitude * torch.sin(3 * math.pi * ys).view(size, 1).expand(size, size)
    return torch.stack([dx, torch.zeros(size, size)], dim=-1).unsqueeze(0)


if __name__ == "__main__":
    from pprint import pprint

    pprint(functional_equivalents())
