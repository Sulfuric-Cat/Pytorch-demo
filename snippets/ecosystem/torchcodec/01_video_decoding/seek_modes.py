"""Seek modes: exact, approximate and custom frame mappings

From torch-tour torchcodec/01, Video decoding. Runs on its own; needs torch, torchcodec.

Generated from src/torch_tour/ecosystem/torchcodec/t01_video_decoding.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import json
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


def seek_modes(frames: int = 240, keyframe_every: int = 24) -> dict[str, Any]:
    """Three ways for the decoder to learn where frame i lives in the file.

    exact (default) scans all packets once when the decoder is built, so
    frame i is always frame i. approximate trusts the header (frame rate and
    duration) and computes positions, which skips the scan; on a constant
    frame rate file like this one both return identical frames, while on a
    variable frame rate file or one with a wrong header approximate can be
    off. custom_frame_mappings supplies the scan result yourself (for example
    precomputed with ffprobe), so you get exact seeking without the scan.
    """
    clip = make_clip(frames=frames, keyframe_every=keyframe_every)
    wanted = [0, frames // 3, frames - 1]

    # Build the mapping that ffprobe would print, from a Demuxer scan:
    # one entry per frame with integer pts and duration in time-base units.
    stream = dec.Demuxer(clip).streams[0]
    index = stream.scan()
    time_base = stream.metadata.time_base
    mapping = {
        "frames": [
            {"pts": round(p / time_base), "duration": round(d / time_base), "key_frame": int(k)}
            for p, d, k in zip(
                index.pts_seconds.tolist(),
                index.duration_seconds.tolist(),
                index.is_key_frame.tolist(),
                strict=True,
            )
        ]
    }
    rows, decoded = [], {}
    for mode in ("exact", "approximate", "custom_frame_mappings"):
        start = time.perf_counter()
        if mode == "custom_frame_mappings":
            decoder = dec.VideoDecoder(clip, custom_frame_mappings=json.dumps(mapping))
        else:
            decoder = dec.VideoDecoder(clip, seek_mode=mode)
        built = time.perf_counter() - start
        start = time.perf_counter()
        batch = decoder.get_frames_at(wanted)
        decoded[mode] = batch.data
        meta = decoder.metadata
        rows.append(
            {
                "mode": mode,
                "construct (ms)": round(1000 * built, 2),
                "decode 3 frames (ms)": round(1000 * (time.perf_counter() - start), 2),
                "num_frames": meta.num_frames,
                # None unless the decoder scanned the file itself.
                "num_frames_from_content": meta.num_frames_from_content,
                "pts of frames": [round(float(p), 3) for p in batch.pts_seconds],
            }
        )
    return {
        "rows": rows,
        "keyframes": index.key_frame_indices.tolist(),
        "same frames in all modes": all(
            torch.equal(decoded["exact"], other) for other in decoded.values()
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(seek_modes())
