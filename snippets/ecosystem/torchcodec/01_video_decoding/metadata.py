"""Container and stream metadata

From torch-tour torchcodec/01, Video decoding. Runs on its own; needs torch, torchcodec.

Generated from src/torch_tour/ecosystem/torchcodec/t01_video_decoding.py by tools/snippets.py. Edit that file, not this one.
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


def _plain(value: Any) -> Any:
    # Fractions (time bases) and None read better as text in a table.
    return value if isinstance(value, int | float | str | bool) else str(value)


def metadata(frames: int = 48, fps: int = 24) -> dict[str, Any]:
    """What a file says about itself (the header) and what a scan of its packets finds.

    `get_container_metadata` reads only the header, so it is cheap and works
    before you know which stream to decode. A `VideoDecoder` in the default
    exact mode also scans every packet once, which fills in the
    `*_from_content` fields. The fields without a suffix are what you should
    use: they prefer the content and fall back to the header.
    """
    clip = make_clip(frames=frames, fps=fps)
    container = dec.get_container_metadata(clip)
    header = container.streams[container.best_video_stream_index]
    decoder = dec.VideoDecoder(clip)
    meta = decoder.metadata
    return {
        "frames": moving_square_video(frames=frames, size=64)[:: max(1, frames // 8)],
        "encoded bytes": clip.numel(),
        "container": {
            "duration_seconds_from_header": container.duration_seconds_from_header,
            "bit_rate_from_header": container.bit_rate_from_header,
            "best_video_stream_index": container.best_video_stream_index,
            # None: the clip has no audio stream.
            "best_audio_stream_index": container.best_audio_stream_index,
            "is a ContainerMetadata": isinstance(container, dec.ContainerMetadata),
            "number of streams": len(container.streams),
            "header metadata class": type(header).__name__,
            "is a StreamMetadata": isinstance(header, dec.StreamMetadata),
            "is a VideoStreamHeaderMetadata": isinstance(header, dec.VideoStreamHeaderMetadata),
        },
        # Every field of the decoder's VideoStreamMetadata, as a table.
        "stream": [
            {"field": f.name, "value": _plain(getattr(meta, f.name))}
            for f in dataclasses.fields(meta)
        ],
        "summary": {
            "codec": meta.codec,
            "pixel_format": meta.pixel_format,
            "width x height": f"{meta.width} x {meta.height}",
            # pts are integers counted in units of the time base; seconds are
            # pts * time_base. MP4 muxers pick a fine time base on purpose.
            "time_base": str(meta.time_base),
            "num_frames (header / content)": (
                f"{meta.num_frames_from_header} / {meta.num_frames_from_content}"
            ),
            "average_fps (header / used)": f"{meta.average_fps_from_header} / {meta.average_fps}",
            "begin / end (content)": (
                f"{meta.begin_stream_seconds_from_content} / {meta.end_stream_seconds_from_content}"
            ),
            "num_frames": meta.num_frames,
            "duration_seconds": meta.duration_seconds,
            "begin_stream_seconds": meta.begin_stream_seconds,
            "end_stream_seconds": meta.end_stream_seconds,
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(metadata())
