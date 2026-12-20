"""Packets without a demuxer: bytes, tensors and pickles

From torch-tour torchcodec/05, Demuxing and packet-level decoding. Runs on its own; needs torch, torchcodec.

Generated from src/torch_tour/ecosystem/torchcodec/t05_demuxing.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import pickle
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


def portable_packets(frames: int = 24) -> dict[str, Any]:
    """Packets and codec parameters are plain data, so decoding can happen elsewhere.

    A packet pickles as its bytes plus timestamps, and codec parameters are a
    picklable dataclass, so a reader process can demux and send packets to
    worker processes that decode. Packet.from_bytes and from_tensor build
    packets from compressed data that never was in a container (a network
    stream, a database row).
    """
    blob = video_file(frames)
    demuxer = dec.Demuxer(blob)
    (stream,) = demuxer.streams
    params = stream.codec_parameters
    stored = [(bytes(p.data.numpy()), p.pts, p.dts, p.duration, p.flags) for p in demuxer]
    # As a worker would receive them: rebuilt from bytes or from tensors.
    rebuilt = []
    for i, (payload, pts, dts, duration, flags) in enumerate(stored):
        if i % 2 == 0:
            rebuilt.append(
                dec.Packet.from_bytes(payload, pts=pts, dts=dts, duration=duration, flags=flags)
            )
        else:
            tensor = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
            rebuilt.append(
                dec.Packet.from_tensor(tensor, pts=pts, dts=dts, duration=duration, flags=flags)
            )
    shipped = pickle.loads(pickle.dumps((params, rebuilt)))
    worker_params, worker_packets = shipped
    decoder = dec.VideoPacketDecoder(worker_params)
    converter = dec.ColorConverter()
    out = []
    for packet in worker_packets:
        out += [converter.convert(raw).data for raw in decoder.decode(packet)]
    out += [converter.convert(raw).data for raw in decoder.drain()]
    reference = dec.VideoDecoder(blob)[:]
    return {
        "packets": len(stored),
        "pickled bytes (params + packets)": len(pickle.dumps((params, rebuilt))),
        "encoded file bytes": blob.numel(),
        "codec parameters survive pickling": worker_params == params,
        "is a VideoCodecParameters": isinstance(params, dec.VideoCodecParameters),
        "is an AudioCodecParameters": isinstance(params, dec.AudioCodecParameters),
        "frames decoded from rebuilt packets": len(out),
        "identical to VideoDecoder": len(out) == len(reference)
        and all(torch.equal(a, b) for a, b in zip(out, reference, strict=True)),
        "is a Packet": isinstance(worker_packets[0], dec.Packet),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(portable_packets())
