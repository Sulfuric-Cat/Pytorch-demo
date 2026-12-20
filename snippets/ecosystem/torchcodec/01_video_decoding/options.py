"""Decoder options and sources

From torch-tour torchcodec/01, Video decoding. Runs on its own; needs torch, torchcodec.

Generated from src/torch_tour/ecosystem/torchcodec/t01_video_decoding.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import io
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


def make_clip(
    frames: int = 48, size: int = 64, fps: int = 24, keyframe_every: int = 12
) -> torch.Tensor:
    """Encode the synthetic moving-square video into MP4 bytes (a 1-D uint8 tensor).

    `keyframe_every` sets the GOP size (FFmpeg's "g" option): a decoder can
    only start decoding at a keyframe, so this decides how far a seek may have
    to decode before it reaches the frame you asked for.
    """
    video = moving_square_video(frames=frames, size=size)
    # crf 18 is close to visually lossless for H.264, so the decoded frames
    # are recognisably the frames that went in.
    return enc.VideoEncoder(video, frame_rate=fps).to_tensor(
        "mp4", crf=18, extra_options={"g": keyframe_every}
    )


def options() -> dict[str, Any]:
    """dimension_order, output_dtype, num_ffmpeg_threads, the accepted sources, cpu_fallback."""
    clip = make_clip()
    nchw = dec.VideoDecoder(clip)
    # NHWC is FFmpeg's native layout: contiguous, and what PIL or matplotlib want.
    nhwc = dec.VideoDecoder(clip, dimension_order="NHWC")
    rows = [
        {
            "option": 'dimension_order="NCHW" (default)',
            "frame shape": tuple(nchw[0].shape),
            "contiguous": nchw[0].is_contiguous(),
            "dtype": str(nchw[0].dtype),
        },
        {
            "option": 'dimension_order="NHWC"',
            "frame shape": tuple(nhwc[0].shape),
            "contiguous": nhwc[0].is_contiguous(),
            "dtype": str(nhwc[0].dtype),
        },
    ]
    for dtype in (torch.float32, "auto"):
        # float32 is scaled to [0, 1]; "auto" picks uint8 for 8-bit (SDR)
        # video and float32 for HDR, so it never loses precision.
        frame = dec.VideoDecoder(clip, output_dtype=dtype)[0]
        rows.append(
            {
                "option": f"output_dtype={dtype}",
                "frame shape": tuple(frame.shape),
                "contiguous": frame.is_contiguous(),
                "dtype": str(frame.dtype),
                "max value": float(frame.max()),
            }
        )
    # More FFmpeg threads help one big decoder; with many decoders running in
    # parallel (DataLoader workers) 1 thread each avoids oversubscription.
    threads = {}
    for n in (1, 2, 0):
        start = time.perf_counter()
        dec.VideoDecoder(clip, num_ffmpeg_threads=n)[:]
        threads[f"num_ffmpeg_threads={n}" + (" (FFmpeg decides)" if n == 0 else "")] = round(
            1000 * (time.perf_counter() - start), 2
        )
    # Any of these sources gives the same frames.
    raw = bytes(clip.numpy())
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "clip.mp4"
        path.write_bytes(raw)
        sources = {
            "pathlib.Path": path,
            "str path": str(path),
            "bytes": raw,
            "uint8 tensor": clip,
            # File-like objects are read on demand: only the needed bytes are
            # fetched, which matters for large remote files.
            "file-like (io.BytesIO)": io.BytesIO(raw),
        }
        same = {
            name: bool(torch.equal(dec.VideoDecoder(src)[7], nchw[7]))
            for name, src in sources.items()
        }
    fallback = nchw.cpu_fallback
    return {
        "rows": rows,
        "decode all frames (ms)": threads,
        "same frame from every source": same,
        "cpu_fallback": {
            "type": type(fallback).__name__,
            "is a CpuFallbackStatus": isinstance(fallback, dec.CpuFallbackStatus),
            # Only meaningful for CUDA decoding (NVDEC may fall back to CPU
            # for unsupported codecs); on a CPU decoder it is known at once.
            "status_known": fallback.status_known,
            "bool (fell back)": bool(fallback),
            "str": str(fallback),
        },
        "stream_index": nchw.stream_index,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(options())
