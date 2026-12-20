"""Frames by index and by time

From torch-tour torchcodec/01, Video decoding. Runs on its own; needs torch, torchcodec.

Generated from src/torch_tour/ecosystem/torchcodec/t01_video_decoding.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchcodec as tc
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


def access_methods(
    index: int = 10, seconds: float = 1.0, start: float = 0.5, stop: float = 1.0, fps: float = 6.0
) -> dict[str, Any]:
    """The six ways to ask for frames, and the timestamps that come back.

    Index methods count frames; time methods ask "which frame is on screen at
    t", i.e. the frame whose interval [pts, pts + duration) contains t. That
    is why `get_frame_played_at(0.99)` returns the frame that started at 0.958.
    """
    clip = make_clip()
    decoder = dec.VideoDecoder(clip)
    calls: dict[str, Any] = {
        f"get_frame_at({index})": decoder.get_frame_at(index),
        f"get_frames_at([0, {index}, 47])": decoder.get_frames_at([0, index, 47]),
        "get_frames_in_range(0, 12, step=3)": decoder.get_frames_in_range(0, 12, step=3),
        f"get_frame_played_at({seconds})": decoder.get_frame_played_at(seconds),
        f"get_frames_played_at([0.0, {seconds}, 1.99])": decoder.get_frames_played_at(
            [0.0, seconds, 1.99]
        ),
        f"get_frames_played_in_range({start}, {stop})": decoder.get_frames_played_in_range(
            start, stop
        ),
        # With fps the decoder resamples time: it returns the frame on screen
        # at each tick of a 1 / fps clock, repeating or skipping frames.
        f"get_frames_played_in_range({start}, {stop}, fps={fps})": (
            decoder.get_frames_played_in_range(start, stop, fps=fps)
        ),
        f"get_all_frames(fps={fps})": decoder.get_all_frames(fps=fps),
    }
    rows, timeline = [], {}
    for name, result in calls.items():
        # A single Frame holds floats; a FrameBatch holds float64 tensors.
        pts = torch.atleast_1d(torch.as_tensor(result.pts_seconds, dtype=torch.float64))
        duration = torch.atleast_1d(torch.as_tensor(result.duration_seconds, dtype=torch.float64))
        rows.append(
            {
                "call": name,
                "returns": type(result).__name__,
                "data shape": tuple(result.data.shape),
                "pts_seconds": [round(float(p), 3) for p in pts],
                "duration_seconds": round(float(duration[0]), 4),
            }
        )
        timeline[name] = (pts.tolist(), duration.tolist())
    one = calls[f"get_frame_at({index})"]
    batch = calls[f"get_frames_at([0, {index}, 47])"]
    return {
        "rows": rows,
        "timeline": timeline,
        "duration": decoder.metadata.duration_seconds,
        "facts": {
            "Frame is a torchcodec.Frame": isinstance(one, tc.Frame),
            "FrameBatch is a torchcodec.FrameBatch": isinstance(batch, tc.FrameBatch),
            # Indexing a FrameBatch gives a FrameBatch again (with 0-d pts),
            # not a Frame, so code written for batches keeps working.
            "type(batch[0])": type(batch[0]).__name__,
            "get_frame_at(i).data equals decoder[i]": bool(torch.equal(one.data, decoder[index])),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(access_methods())
