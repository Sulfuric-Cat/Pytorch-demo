"""Multi-stream Encoder: video and audio, written incrementally

From torch-tour torchcodec/03, Video encoding, clip samplers and decoder transforms. Runs on its own; needs torch, torchcodec.

Generated from src/torch_tour/ecosystem/torchcodec/t03_encoding_samplers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import io
import math
import tempfile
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


def multi_stream(chunks: int = 4, frames_per_chunk: int = 12) -> dict[str, Any]:
    """The Encoder adds streams first, then takes frames and samples in pieces.

    VideoEncoder and AudioEncoder need the whole signal up front. Encoder
    accepts it as it is produced (a renderer, a simulator, a live source)
    and can mux several streams into one container.
    """
    video = textured_video(frames=chunks * frames_per_chunk)
    rate, fps = 16000, 24
    samples_per_chunk = rate * frames_per_chunk // fps
    t = torch.arange(chunks * samples_per_chunk) / rate
    tone = (0.4 * torch.sin(2 * math.pi * 440 * t)).unsqueeze(0)
    buffer = io.BytesIO()
    encoder = enc.Encoder()
    video_stream = encoder.add_video(height=96, width=96, frame_rate=fps, codec="libx264", crf=18)
    audio_stream = encoder.add_audio(sample_rate=rate, num_channels=1)
    # The with-block calls close(), which flushes the codecs and writes the
    # container trailer; without it the file is truncated.
    with encoder.open_file_like(buffer, format="mkv"):
        for i in range(chunks):
            video_stream.add_frames(video[i * frames_per_chunk : (i + 1) * frames_per_chunk])
            audio_stream.add_samples(tone[:, i * samples_per_chunk : (i + 1) * samples_per_chunk])
    blob = buffer.getvalue()
    # The same steps without a with-block, to a path.
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "video_only.mp4"
        second = enc.Encoder()
        stream = second.add_video(height=96, width=96, frame_rate=fps)
        second.open_file(path)
        stream.add_frames(video)
        second.close()
        path_frames = len(dec.VideoDecoder(path))
    meta = dec.get_container_metadata(blob)
    return {
        "streams": [
            {
                "index": s.stream_index,
                "media_type": s.media_type,
                "codec": s.codec,
                "duration_seconds_from_header": s.duration_seconds_from_header,
            }
            for s in meta.streams
        ],
        "facts": {
            "bytes": len(blob),
            "decoded video frames": len(dec.VideoDecoder(blob)),
            "decoded audio shape": tuple(dec.AudioDecoder(blob).get_all_samples().data.shape),
            "frames via open_file + close": path_frames,
            "VideoStream type": type(video_stream).__name__,
            "is an encoders.VideoStream": isinstance(video_stream, enc.VideoStream),
            "is an encoders.AudioStream": isinstance(audio_stream, enc.AudioStream),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(multi_stream())
