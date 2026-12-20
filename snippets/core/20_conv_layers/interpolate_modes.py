"""interpolate: modes, align_corners and antialias

From torch-tour core/20, Convolution, pooling and vision layers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t20_conv_layers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def test_image(size: int = 48) -> torch.Tensor:
    """A synthetic grayscale image (size, size) with edges in every direction.

    A bright square, a disc, a diagonal line and a smooth ramp: enough structure
    to tell an edge detector from a blur at a glance, with no dataset needed.
    """
    ys, xs = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    img = 0.25 * xs / (size - 1)
    q = size // 8
    img[q : 3 * q, q : 3 * q] = 1.0
    disc = (ys - 5.5 * q) ** 2 + (xs - 5.5 * q) ** 2 <= (1.6 * q) ** 2
    img[disc] = 0.8
    line = (ys - (size - 1 - xs)).abs() <= 0
    img[line] = 1.0
    return img.float()


def interpolate_modes(
    scale: float = 3.0, align_corners: bool = False, antialias: bool = False, size: int = 24
) -> dict[str, Any]:
    """Resize one image with every mode, up or down.

    Downscaling without `antialias` samples a few source pixels and skips the
    rest, so fine patterns turn into moire. `antialias=True` (bilinear and
    bicubic only) averages over the whole footprint first.
    """
    img = test_image(size)
    # Thin stripes (one bright column in every three, mean 1/3): the classic
    # input on which naive downsampling fails.
    img[:, size // 2 :] = (torch.arange(size - size // 2) % 3 == 0).float()
    x = img.view(1, 1, size, size)
    out: dict[str, torch.Tensor] = {"input": img}
    for mode in ("nearest", "nearest-exact", "area", "bilinear", "bicubic"):
        kwargs: dict[str, Any] = {}
        if mode in ("bilinear", "bicubic"):
            # Only the interpolating modes accept these two options.
            kwargs = {"align_corners": align_corners, "antialias": antialias}
        out[mode] = F.interpolate(x, scale_factor=scale, mode=mode, **kwargs)[0, 0]

    ramp = torch.tensor([[[0.0, 10.0]]])
    volume = torch.rand(1, 1, 2, 2, 2, generator=torch.Generator().manual_seed(0))
    facts = {
        "output size": tuple(out["bilinear"].shape),
        # Bicubic overshoots: values can leave the input range. Clamp images after it.
        "bicubic range": (float(out["bicubic"].min()), float(out["bicubic"].max())),
        "bilinear range": (float(out["bilinear"].min()), float(out["bilinear"].max())),
        # align_corners=True maps the first and last samples exactly onto the
        # ends. False (the default) treats samples as pixel centres, so the new
        # samples near the border sit outside the old centres and repeat the edge value.
        "linear [0, 10] -> 5, align_corners=False": F.interpolate(
            ramp, size=5, mode="linear", align_corners=False
        )
        .flatten()
        .tolist(),
        "linear [0, 10] -> 5, align_corners=True": F.interpolate(
            ramp, size=5, mode="linear", align_corners=True
        )
        .flatten()
        .tolist(),
        "trilinear (1,1,2,2,2) x2 ->": tuple(
            F.interpolate(volume, scale_factor=2, mode="trilinear").shape
        ),
        "size= instead of scale_factor=": tuple(F.interpolate(x, size=(5, 7)).shape),
    }
    return {"images": out, "facts": facts}


if __name__ == "__main__":
    from pprint import pprint

    pprint(interpolate_modes())
