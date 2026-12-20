"""Interleaved audio and video, AudioConverter

From torch-tour torchcodec/05, Demuxing and packet-level decoding. Runs on its own; needs torch, torchcodec.

Generated from src/torch_tour/ecosystem/torchcodec/t05_demuxing.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import dataclasses
import io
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


def av_file(seconds: float = 2.0) -> bytes:
    """An MP4 file with one video and one AAC audio stream, written by the multi-stream Encoder."""
    fps, rate = 24, 16000
    frames = int(seconds * fps)
    t = torch.arange(int(seconds * rate)) / rate
    tone = 0.5 * torch.sin(2 * math.pi * 440 * t)
    stereo = torch.stack([tone, 0.5 * torch.sin(2 * math.pi * 660 * t)])
    buffer = io.BytesIO()
    encoder = enc.Encoder()
    video = encoder.add_video(height=64, width=64, frame_rate=fps, codec="libx264", crf=18)
    audio = encoder.add_audio(sample_rate=rate, num_channels=2)
    with encoder.open_file_like(buffer, format="mp4"):
        video.add_frames(moving_square_video(frames=frames, size=64))
        audio.add_samples(stereo)
    return buffer.getvalue()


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


def audio_and_video(sample_rate: int = 8000, num_channels: int = 1) -> dict[str, Any]:
    """Follow both streams of one file and route each packet by stream_index.

    The muxer interleaves the streams roughly in timestamp order, so a player
    never has to read far ahead in either one. Audio packets decode to
    RawAudioSamples in the
    codec's own sample format; an AudioConverter makes float32 in [-1, 1] at
    the rate and channel count you ask for. A resampler keeps a few samples
    of history, so the converter also has a drain().
    """
    blob = av_file()
    demuxer = dec.Demuxer(blob, streams=("video", "audio"))
    video, audio = demuxer.streams
    decoders = {
        video.index: dec.VideoPacketDecoder(video.codec_parameters),
        audio.index: dec.AudioPacketDecoder(audio.codec_parameters),
    }
    converter = dec.AudioConverter(sample_rate=sample_rate, num_channels=num_channels)
    order, raw_audio, chunks, frames = [], [], [], 0
    for packet in demuxer:
        order.append("V" if packet.stream_index == video.index else "A")
        for out in decoders[packet.stream_index].decode(packet):
            if packet.stream_index == audio.index:
                raw_audio.append(out)
                chunks.append(converter.convert(out).data)
            else:
                frames += 1
    for out in decoders[audio.index].drain():
        raw_audio.append(out)
        chunks.append(converter.convert(out).data)
    frames += len(decoders[video.index].drain())
    chunks.append(converter.drain().data)
    samples = torch.cat(chunks, dim=1)
    reference = dec.AudioDecoder(blob, sample_rate=sample_rate, num_channels=num_channels)
    expected = reference.get_all_samples().data
    first = raw_audio[0]
    audio_params = audio.codec_parameters
    # reset() clears the decoder and resampler state, as required after a seek.
    decoders[audio.index].reset()
    converter.reset()
    n = min(samples.shape[1], expected.shape[1])
    return {
        # V = video packet, A = audio packet, in file order.
        "interleaving": "".join(order),
        "samples": samples,
        "sample_rate": sample_rate,
        "facts": {
            "video frames decoded": frames,
            "audio packets": order.count("A"),
            "AudioStream.metadata type": type(audio.metadata).__name__,
            "is an AudioStreamHeaderMetadata": isinstance(
                audio.metadata, dec.AudioStreamHeaderMetadata
            ),
            "is an AudioStream": isinstance(audio, dec.AudioStream),
            "is a VideoStream": isinstance(video, dec.VideoStream),
            "codec": audio_params.codec,
            "frame_size (samples per packet)": audio_params.frame_size,
            "initial_padding": audio_params.initial_padding,
            "RawAudioSamples dtype": str(first.data.dtype),
            "RawAudioSamples num_channels x num_samples": (
                f"{first.num_channels} x {first.num_samples}"
            ),
            "RawAudioSamples sample_rate": first.sample_rate,
            "first pts / pts_seconds / duration_seconds": (
                f"{first.pts} / {first.pts_seconds} / {first.duration_seconds:.4f}"
            ),
            "is a RawAudioSamples": isinstance(first, dec.RawAudioSamples),
            "converted shape": tuple(samples.shape),
            "AudioDecoder shape": tuple(expected.shape),
            "max difference to AudioDecoder": float((samples[:, :n] - expected[:, :n]).abs().max()),
        },
        "audio codec parameters": _fields(audio_params),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(audio_and_video())
