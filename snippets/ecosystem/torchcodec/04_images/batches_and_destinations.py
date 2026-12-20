"""Batches and destinations

From torch-tour torchcodec/04, Image decoding and encoding. Runs on its own; needs torch, torchcodec.

Generated from src/torch_tour/ecosystem/torchcodec/t04_images.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import io
import math
import tempfile
import time
from pathlib import Path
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


def _error(err: Exception) -> str:
    return str(err).strip().splitlines()[-1][-120:]


def batches_and_destinations(batch: int = 8) -> dict[str, Any]:
    """decode_jpeg takes a list and returns a list; encoders write to tensor, file or file-like.

    Passing a list lets the decoder parallelise (on CUDA it uses nvJPEG's
    batched path). Encoders take uint8 (C, H, W) tensors with 1 or 3
    channels only: no alpha and no 16-bit output.
    """
    image = test_image()
    blobs = [enc.JpegEncoder(image.roll(i * 8, dims=2)).to_tensor(quality=80) for i in range(batch)]
    start = time.perf_counter()
    as_list = dec.decode_jpeg(blobs)
    list_ms = 1000 * (time.perf_counter() - start)
    start = time.perf_counter()
    one_by_one = [dec.decode_jpeg(b) for b in blobs]
    loop_ms = 1000 * (time.perf_counter() - start)
    jpeg, png = enc.JpegEncoder(image), enc.PngEncoder(image)
    with tempfile.TemporaryDirectory() as folder:
        jpeg.to_file(Path(folder) / "image.jpg", quality=80)
        png.to_file(Path(folder) / "image.png")
        on_disk = {p.name: p.stat().st_size for p in sorted(Path(folder).iterdir())}
        # File paths decode directly.
        from_path = dec.decode_image(Path(folder) / "image.png")
    jpeg_buffer, png_buffer = io.BytesIO(), io.BytesIO()
    jpeg.to_file_like(jpeg_buffer, quality=80)
    png.to_file_like(png_buffer)
    refusals = {}
    for name, bad in (
        ("4 channels (RGBA)", torch.zeros(4, 8, 8, dtype=torch.uint8)),
        ("float32", torch.zeros(3, 8, 8)),
    ):
        try:
            enc.PngEncoder(bad).to_tensor()
            refusals[name] = "accepted"
        except (RuntimeError, ValueError) as err:
            refusals[name] = _error(err)[-70:]
    return {
        "type returned for a list": type(as_list).__name__,
        "len": len(as_list),
        "list equals one by one": all(
            torch.equal(a, b) for a, b in zip(as_list, one_by_one, strict=True)
        ),
        "decode list (ms)": round(list_ms, 2),
        "decode in a loop (ms)": round(loop_ms, 2),
        "files written by to_file (bytes)": on_disk,
        "to_file_like jpeg bytes": len(jpeg_buffer.getvalue()),
        "to_file_like png bytes": len(png_buffer.getvalue()),
        "decode_image(Path) equals the original": bool(torch.equal(from_path, image)),
        "PngEncoder refuses": refusals,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(batches_and_destinations())
