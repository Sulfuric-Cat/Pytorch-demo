"""Exact seek from a FrameIndex

From torch-tour torchcodec/05, Demuxing and packet-level decoding. Runs on its own; needs torch, torchcodec.

Generated from src/torch_tour/ecosystem/torchcodec/t05_demuxing.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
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


def video_file(frames: int = 48, keyframe_every: int = 12) -> torch.Tensor:
    """An H.264 MP4 of the moving square. x264 uses B-frames by default, which
    is what makes decoding order differ from display order."""
    video = moving_square_video(frames=frames, size=64)
    return enc.VideoEncoder(video, frame_rate=24).to_tensor(
        "mp4", codec="libx264", crf=18, extra_options={"g": keyframe_every}
    )


def exact_seek(target: float = 1.3, frames: int = 48, keyframe_every: int = 12) -> dict[str, Any]:
    """Reach the frame on screen at `target` seconds the way exact mode does.

    scan() reads every packet header once (no decoding) and returns a
    FrameIndex. index_at finds the frame, key_frame_seconds_for the keyframe
    to seek to; after Demuxer.seek every decoder must be reset(), then frames
    before the target are decoded and dropped. Their number is the hidden
    price of a seek, and it grows with the keyframe interval.
    """
    blob = video_file(frames, keyframe_every)
    demuxer = dec.Demuxer(blob)
    (stream,) = demuxer.streams
    # scan() must come before any packet is read from this demuxer.
    index = stream.scan()
    wanted = index.index_at(target)
    want_pts = float(index.pts_seconds[wanted])
    seek_to = index.key_frame_seconds_for(want_pts)
    decoder = dec.VideoPacketDecoder(stream.codec_parameters)
    demuxer.seek(seek_to)
    decoder.reset()
    decoded: list[float] = []
    found = None

    def take(raw_frames: list) -> Any:
        for raw in raw_frames:
            decoded.append(raw.pts_seconds)
            if math.isclose(raw.pts_seconds, want_pts):
                return raw
        return None

    for packet in demuxer:
        found = take(decoder.decode(packet))
        if found is not None:
            break
    if found is None:
        found = take(decoder.drain())
    frame = dec.ColorConverter().convert(found).data
    step = float(index.duration_seconds[0])
    return {
        "frame": frame,
        # For a timeline figure: (pts list, duration list) per row.
        "timeline": {
            "keyframes": (
                index.pts_seconds[index.key_frame_indices].tolist(),
                [step] * len(index.key_frame_indices),
            ),
            "decoded and dropped": (decoded[:-1], [step] * (len(decoded) - 1)),
            "the wanted frame": ([want_pts], [step]),
        },
        "duration": index.end_stream_seconds_from_content,
        "keyframes (s)": index.pts_seconds[index.key_frame_indices].tolist(),
        "facts": {
            "num_frames_from_content": index.num_frames_from_content,
            "len(index)": len(index),
            "begin / end (s)": (
                f"{index.begin_stream_seconds_from_content} / "
                f"{index.end_stream_seconds_from_content}"
            ),
            "average_fps_from_content": index.average_fps_from_content,
            "key_frame_indices": index.key_frame_indices.tolist(),
            "is_key_frame (first 14)": index.is_key_frame[:14].int().tolist(),
            "duration_seconds[0]": float(index.duration_seconds[0]),
            f"index_at({target})": wanted,
            "seek to keyframe at (s)": seek_to,
            "frames decoded to get there": len(decoded),
            "equals VideoDecoder.get_frame_played_at": bool(
                torch.equal(frame, dec.VideoDecoder(blob).get_frame_played_at(target).data)
            ),
            "index_at for a tensor of times": index.index_at(
                torch.tensor([0.0, 0.5, 1.0])
            ).tolist(),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(exact_seek())
