"""JPEG quality and PNG compression level

From torch-tour torchcodec/04, Image decoding and encoding. Runs on its own; needs torch, torchcodec.

Generated from src/torch_tour/ecosystem/torchcodec/t04_images.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
import time
from typing import Any

import torch
import torchcodec.decoders as dec
import torchcodec.encoders as enc


def test_image(height: int = 96, width: int = 128) -> torch.Tensor:
    """A uint8 RGB image with what codecs find hard: sharp edges, smooth ramps and fine detail."""
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    ramp = x / (width - 1)
    # Smooth color: red on the left fading to blue on the right.
    image = torch.stack([1 - ramp, 0.3 + 0 * ramp, ramp])
    # Fine detail in brightness only: diagonal stripes in the top half,
    # a hard-edged checkerboard in the bottom half.
    stripes = 0.5 + 0.5 * torch.sin(2 * math.pi * (x + y) / 6)
    checker = ((x // 8 + y // 8) % 2).float()
    brightness = torch.where(y < height // 2, 0.55 + 0.45 * stripes, 0.4 + 0.6 * checker)
    image = image * brightness
    # A sharp color edge: a yellow disk.
    disk = (x - width * 0.7) ** 2 + (y - height * 0.5) ** 2 < (height * 0.22) ** 2
    image[:, disk] = torch.tensor([1.0, 0.9, 0.1]).unsqueeze(1)
    return (255 * image).round().clamp(0, 255).to(torch.uint8)


def quality_curves(qualities: str = "1,5,10,20,30,50,70,85,95,100") -> dict[str, Any]:
    """JPEG trades size for error; PNG is lossless at every level and trades size for time.

    JPEG throws away high-frequency detail in 8 x 8 blocks and stores color at
    half resolution, which is why its errors appear first on the stripes and
    the edges. PNG's compression_level (0 to 9) only changes how hard zlib
    searches for repeats.
    """
    image = test_image()
    jpeg: dict[str, list] = {"quality": [], "bytes": [], "mean abs error": [], "PSNR (dB)": []}
    crops = {}
    for quality in [int(q) for q in qualities.split(",")]:
        blob = enc.JpegEncoder(image).to_tensor(quality=quality)
        back = dec.decode_jpeg(blob)
        mse = (back.float() - image.float()).pow(2).mean()
        jpeg["quality"].append(quality)
        jpeg["bytes"].append(blob.numel())
        jpeg["mean abs error"].append(round(float((back.float() - image.float()).abs().mean()), 2))
        jpeg["PSNR (dB)"].append(
            round(float(10 * torch.log10(255**2 / mse)), 2) if mse > 0 else math.inf
        )
        # Keep a zoomed crop of the stripes and the disk edge, where errors show first.
        if quality in (5, 30, 95):
            crops[f"quality {quality}"] = back[:, 24:72, 56:104]
    png = []
    # Timings are tiny and noisy for a small image; the size column is the point.
    for level in range(10):
        start = time.perf_counter()
        blob = enc.PngEncoder(image).to_tensor(compression_level=level)
        elapsed = time.perf_counter() - start
        png.append(
            {
                "compression_level": level,
                "bytes": blob.numel(),
                "encode (ms)": round(1000 * elapsed, 2),
                "lossless": bool(torch.equal(dec.decode_png(blob), image)),
            }
        )
    return {
        "jpeg": jpeg,
        "png": png,
        "raw bytes": image.numel(),
        "crops": {"original": image[:, 24:72, 56:104], **crops},
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(quality_curves())
