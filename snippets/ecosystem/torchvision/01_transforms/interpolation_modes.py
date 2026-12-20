"""Interpolation modes and antialiasing

From torch-tour torchvision/01, Transforms v2: geometry and color. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t01_transforms.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torchvision.transforms.v2 as v2
import torchvision.transforms.v2.functional as F
import torchvision.tv_tensors as tv_tensors


def _zone_plate(size: int) -> torch.Tensor:
    # Concentric rings whose frequency grows with the radius: every frequency
    # at once, so aliasing appears as false rings (moire) after a bad resize.
    ys, xs = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    r2 = (ys - size / 2) ** 2 + (xs - size / 2) ** 2
    plate = 0.5 + 0.5 * torch.cos(math.pi * r2 / size)
    return (255 * plate).round().to(torch.uint8).expand(3, -1, -1)


def interpolation_modes(scale: float = 0.25, antialias: bool = True) -> dict[str, Any]:
    """Downscale a zone plate with every `InterpolationMode` that tensors support.

    Shrinking without a low-pass filter keeps only every n-th pixel and turns
    fine detail into false patterns. `antialias=True` (the default for v2) filters
    first; it applies to bilinear and bicubic, while nearest never smooths.
    """
    big = tv_tensors.Image(_zone_plate(256))
    out_size = max(8, round(256 * scale))
    modes = {
        "NEAREST": v2.InterpolationMode.NEAREST,
        "NEAREST_EXACT": v2.InterpolationMode.NEAREST_EXACT,
        "BILINEAR": v2.InterpolationMode.BILINEAR,
        "BICUBIC": v2.InterpolationMode.BICUBIC,
    }
    images = {"original 256 px": big}
    # Aliasing energy: how far the small image is from an ideal area average
    # (box filter). Lower means fewer false rings.
    reference = F.resize(big.float(), [out_size, out_size], antialias=True)
    error = {}
    for name, mode in modes.items():
        small = F.resize(big, [out_size, out_size], interpolation=mode, antialias=antialias)
        images[f"{name} -> {out_size} px"] = small
        error[name] = float((small.float() - reference).abs().mean())
    return {
        "images": images,
        "mean abs difference from antialiased bilinear": error,
        # BOX, HAMMING and LANCZOS exist in the enum for PIL images only.
        "all modes in the enum": [m.name for m in v2.InterpolationMode],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(interpolation_modes())
