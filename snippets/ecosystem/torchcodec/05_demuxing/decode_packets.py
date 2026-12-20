"""Packet decoder: delay, drain, raw YUV planes and color conversion

From torch-tour torchcodec/05, Demuxing and packet-level decoding. Runs on its own; needs torch, torchcodec.

Generated from src/torch_tour/ecosystem/torchcodec/t05_demuxing.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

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


def decode_packets(frames: int = 24) -> dict[str, Any]:
    """Feed packets one at a time and record what comes out of the decoder.

    A decoder may need several packets before it can output anything (the
    codec parameters' video_delay says how many) and keeps the last frames
    until drain() says the stream has ended. What it returns are RawFrames:
    planes in the codec's pixel format (here Y at full size, U and V at half
    width and height) whose rows are padded, so they are strided views.
    ColorConverter turns them into the same RGB tensor VideoDecoder gives.
    """
    blob = video_file(frames)
    demuxer = dec.Demuxer(blob)
    (stream,) = demuxer.streams
    params = stream.codec_parameters
    decoder = dec.VideoPacketDecoder(params)
    converter = dec.ColorConverter()
    timeline, raw_frames = [], []
    for i, packet in enumerate(demuxer):
        out = decoder.decode(packet)
        raw_frames += out
        timeline.append({"packet in": i, "pts in": packet.pts, "frames out": [f.pts for f in out]})
    # Nothing more will come; the decoder hands back what it was holding.
    tail = decoder.drain()
    raw_frames += tail
    timeline.append({"packet in": "drain()", "pts in": None, "frames out": [f.pts for f in tail]})
    frame = raw_frames[5]
    y, u, v = frame.planes
    rgb = converter.convert(frame)
    reference = dec.VideoDecoder(blob)[5]
    return {
        "timeline": timeline,
        "facts": {
            "isinstance RawFrame": isinstance(frame, dec.RawFrame),
            "video_delay (codec parameters)": params.video_delay,
            "codec": params.codec,
            "frames before the first output": next(
                i for i, row in enumerate(timeline) if row["frames out"]
            ),
            "frames returned by drain()": len(tail),
            "output pts are in display order": [f.pts for f in raw_frames]
            == sorted(f.pts for f in raw_frames),
        },
        "raw frame 5": {
            "pixel_format": frame.pixel_format,
            "width x height": f"{frame.width} x {frame.height}",
            "bit_depth": frame.bit_depth,
            "color_space": frame.color_space,
            "color_range": frame.color_range,
            "color_primaries": frame.color_primaries,
            "color_transfer_characteristic": frame.color_transfer_characteristic,
            "rotation": frame.rotation,
            "pts (time-base units)": frame.pts,
            "pts_seconds": frame.pts_seconds,
            "duration_seconds": frame.duration_seconds,
            # Only set for frames decoded on a CUDA device.
            "storage_cuda": frame.storage_cuda,
            "planes (shape, stride)": [(tuple(p.shape), p.stride()) for p in frame.planes],
            "Y plane contiguous": y.is_contiguous(),
            "ColorConverter output": f"{type(rgb).__name__} {tuple(rgb.data.shape)}",
            "equals VideoDecoder()[5]": bool(torch.equal(rgb.data, reference)),
        },
        "planes": {"Y (luma)": y.clone(), "U (blue diff)": u.clone(), "V (red diff)": v.clone()},
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(decode_packets())
