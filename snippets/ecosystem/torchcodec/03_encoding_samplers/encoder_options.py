"""Pixel formats, presets and containers

From torch-tour torchcodec/03, Video encoding, clip samplers and decoder transforms. Runs on its own; needs torch, torchcodec.

Generated from src/torch_tour/ecosystem/torchcodec/t03_encoding_samplers.py by tools/snippets.py. Edit that file, not this one.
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


def encoder_options(frames: int = 48) -> dict[str, Any]:
    """The other knobs of VideoEncoder and the three ways to write the result.

    `pixel_format` sets how color is stored (yuv420p is what every player
    supports), `preset` trades encoding time for size at the same quality,
    and `extra_options` passes any FFmpeg codec option, here the keyframe
    interval "g". The container comes from the file extension or `format`.
    """
    video = textured_video(frames=frames)
    rows = []
    for label, codec, pixel_format in (
        ("x264 yuv420p", "libx264", "yuv420p"),
        ("x264 yuv422p", "libx264", "yuv422p"),
        ("x264 yuv444p", "libx264", "yuv444p"),
        # libx264rgb codes the RGB planes directly, so lossless means exact.
        ("x264rgb rgb24", "libx264rgb", "rgb24"),
    ):
        try:
            encoded = enc.VideoEncoder(video, frame_rate=24).to_tensor(
                "mkv", codec=codec, pixel_format=pixel_format, crf=0
            )
        except RuntimeError as err:
            rows.append({"setting": label, "error": _short(err)})
            continue
        decoder = dec.VideoDecoder(encoded)
        rows.append(
            {
                "setting": label + ", crf 0",
                "stored as": decoder.metadata.pixel_format,
                "bytes": encoded.numel(),
                "PSNR (dB)": psnr(decoder[:], video),
            }
        )
    for preset in ("ultrafast", "medium", "veryslow"):
        start = time.perf_counter()
        encoded = enc.VideoEncoder(video, frame_rate=24).to_tensor(
            "mp4", codec="libx264", crf=23, preset=preset
        )
        rows.append(
            {
                "setting": f"x264 crf 23, preset {preset}",
                "stored as": "yuv420p",
                "bytes": encoded.numel(),
                "PSNR (dB)": round(psnr(dec.VideoDecoder(encoded)[:], video), 2),
                "encode (ms)": round(1000 * (time.perf_counter() - start), 1),
            }
        )
    encoder = enc.VideoEncoder(video, frame_rate=24)
    with tempfile.TemporaryDirectory() as folder:
        sizes = {}
        for ext in ("mp4", "mkv", "webm", "avi"):
            path = Path(folder) / f"clip.{ext}"
            try:
                # The extension picks the container and its default codec.
                encoder.to_file(path, extra_options={"g": 12})
                meta = dec.VideoDecoder(path).metadata
                sizes[f"to_file clip.{ext}"] = f"{path.stat().st_size} bytes, {meta.codec}"
            except RuntimeError as err:
                sizes[f"to_file clip.{ext}"] = _short(err)
    buffer = io.BytesIO()
    encoder.to_file_like(buffer, "mkv")
    sizes["to_file_like(BytesIO, 'mkv')"] = f"{len(buffer.getvalue())} bytes"
    sizes["to_tensor('mkv')"] = f"{encoder.to_tensor('mkv').numel()} bytes"
    return {"rows": rows, "destinations": sizes, "raw bytes": video.numel()}


if __name__ == "__main__":
    from pprint import pprint

    pprint(encoder_options())
