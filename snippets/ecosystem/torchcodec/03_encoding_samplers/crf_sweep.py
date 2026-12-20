"""Quality (crf) against file size

From torch-tour torchcodec/03, Video encoding, clip samplers and decoder transforms. Runs on its own; needs torch, torchcodec.

Generated from src/torch_tour/ecosystem/torchcodec/t03_encoding_samplers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
import time
from typing import Any

import torch
import torchcodec.decoders as dec
import torchcodec.encoders as enc


def moving_square_video(frames: int = 24, size: int = 64) -> torch.Tensor:
    """A uint8 video of shape (frames, 3, size, size): a square crossing a gradient."""
    ramp = torch.linspace(0, 255, size).round().to(torch.uint8)
    video = torch.zeros(frames, 3, size, size, dtype=torch.uint8)
    video[:, 2] = ramp.view(1, 1, size)  # blue gradient left to right
    side = size // 4
    for f in range(frames):
        x = int((size - side) * f / max(frames - 1, 1))
        video[f, 0, size // 2 - side // 2 : size // 2 + side // 2, x : x + side] = 255
    return video


# Codecs to try for the quality sweep, with a container that accepts them.
CODECS = {"libx264": "mp4", "libvpx-vp9": "webm", "libaom-av1": "mp4", "mpeg4": "mp4"}


def textured_video(frames: int = 48, size: int = 96) -> torch.Tensor:
    """The moving square over a gradient, plus drifting stripes in the green channel.

    The plain moving square compresses to almost nothing; the stripes give
    the encoder fine detail to spend (or save) bits on, so quality settings
    make a visible difference.
    """
    video = moving_square_video(frames=frames, size=size)
    y, x = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    for f in range(frames):
        stripes = 0.5 + 0.5 * torch.sin(2 * math.pi * (x + y + 2 * f) / 12)
        video[f, 1] = (90 * stripes).round().to(torch.uint8)
    return video


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    """Peak signal-to-noise ratio in dB for uint8 images; inf when identical."""
    mse = (a.float() - b.float()).pow(2).mean()
    return math.inf if mse == 0 else float(10 * torch.log10(255**2 / mse))


def _short(err: Exception) -> str:
    return str(err).strip().splitlines()[-1][-100:]


def crf_sweep(codec: str = "libx264", crfs: str = "0,10,18,23,28,35,42,51") -> dict[str, Any]:
    """Encode the same clip at several crf values, in 4:2:0 and 4:4:4 chroma.

    crf (constant rate factor) asks for a constant perceived quality: lower
    is better and larger, 0 is lossless for x264. With yuv420p the PSNR stops
    rising long before crf 0, because 4:2:0 keeps color at half resolution
    in both directions: that loss happens before the codec even starts.
    Encoders that do not use crf (mpeg4 here) ignore it, and the curve is flat.
    """
    video = textured_video()
    # VP9 only goes in WebM/MKV; MKV is the fallback that takes almost anything.
    container = CODECS.get(codec, "mkv")
    curves: dict[str, dict[str, list]] = {}
    worst: torch.Tensor | None = None
    for pixel_format in ("yuv420p", "yuv444p"):
        curve: dict[str, list] = {"crf": [], "bytes": [], "PSNR (dB)": [], "encode (ms)": []}
        for crf in [int(c) for c in crfs.split(",")]:
            start = time.perf_counter()
            try:
                encoded = enc.VideoEncoder(video, frame_rate=24).to_tensor(
                    container, codec=codec, crf=crf, pixel_format=pixel_format
                )
            except RuntimeError as err:
                # Some builds lack a codec or reject a pixel format: record it, go on.
                curve.setdefault("errors", []).append(f"crf {crf}: {_short(err)}")
                continue
            elapsed = time.perf_counter() - start
            decoded = dec.VideoDecoder(encoded)[:]
            curve["crf"].append(crf)
            curve["bytes"].append(encoded.numel())
            curve["PSNR (dB)"].append(round(psnr(decoded, video), 2))
            curve["encode (ms)"].append(round(1000 * elapsed, 1))
            if pixel_format == "yuv420p":
                worst = decoded
        curves[pixel_format] = curve
    return {
        "codec": codec,
        "curves": curves,
        "raw bytes": video.numel(),
        "original vs highest crf (frame 24)": torch.stack(
            [video[24], worst[24] if worst is not None else video[24]]
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(crf_sweep())
