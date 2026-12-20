"""Packets: decoding order, display order and keyframes

From torch-tour torchcodec/05, Demuxing and packet-level decoding. Runs on its own; needs torch, torchcodec.

Generated from src/torch_tour/ecosystem/torchcodec/t05_demuxing.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import dataclasses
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


def _fields(obj: Any) -> list[dict[str, str]]:
    """Every dataclass field as a row; long binary values are summarised."""
    rows = []
    for field in dataclasses.fields(obj):
        if field.name.startswith("_"):
            continue
        value = getattr(obj, field.name)
        text = f"{len(value)} bytes" if isinstance(value, bytes) else str(value)
        rows.append({"field": field.name, "value": text})
    return rows


def packets(frames: int = 48, keyframe_every: int = 12) -> dict[str, Any]:
    """Iterate a Demuxer and tabulate every compressed packet.

    pts says when a frame is shown, dts when it must be decoded. With
    B-frames (frames predicted from a later frame too) the later frame has
    to be decoded first, so pts jumps around while dts rises steadily.
    Keyframes (flags & 1) are self-contained and much larger.
    """
    blob = video_file(frames, keyframe_every)
    demuxer = dec.Demuxer(blob, streams="video")
    (stream,) = demuxer.streams
    time_base = stream.metadata.time_base
    rows = []
    # Iterating calls Demuxer.__next__ until the container ends.
    for order, packet in enumerate(demuxer):
        rows.append(
            {
                "decode order": order,
                "stream_index": packet.stream_index,
                "pts": packet.pts,
                "dts": packet.dts,
                "pts (s)": round(float(packet.pts * time_base), 4),
                "duration": packet.duration,
                "size (bytes)": packet.data.numel(),
                "keyframe": bool(packet.flags & 1),
                "side_data": list(packet.side_data),
            }
        )
    meta = demuxer.metadata
    return {
        "rows": rows,
        "container": {
            "metadata type": type(meta).__name__,
            "is a DemuxerMetadata": isinstance(meta, dec.DemuxerMetadata),
            "duration_seconds_from_header": meta.duration_seconds_from_header,
            "bit_rate_from_header": meta.bit_rate_from_header,
            "best_video_stream_index": meta.best_video_stream_index,
            "best_audio_stream_index": meta.best_audio_stream_index,
            "stream": repr(stream),
            "stream.metadata type": type(stream.metadata).__name__,
            "is a VideoStreamHeaderMetadata": isinstance(
                stream.metadata, dec.VideoStreamHeaderMetadata
            ),
            "time_base": str(time_base),
            "pts in decode order is sorted": [r["pts"] for r in rows]
            == sorted(r["pts"] for r in rows),
            "dts in decode order is sorted": [r["dts"] for r in rows]
            == sorted(r["dts"] for r in rows),
        },
        "codec parameters": _fields(stream.codec_parameters),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(packets())
