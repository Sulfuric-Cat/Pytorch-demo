"""Decoding a range: AudioSamples and their timestamps

From torch-tour torchcodec/02, Audio decoding and encoding. Runs on its own; needs torch, torchcodec.

Generated from src/torch_tour/ecosystem/torchcodec/t02_audio.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import torch
import torchcodec as tc
import torchcodec.decoders as dec
import torchcodec.encoders as enc


def test_signal(seconds: float = 2.0, sample_rate: int = 16000) -> torch.Tensor:
    """A stereo float32 signal in [-1, 1]: a rising chirp left, a C major chord right.

    A chirp sweeps every frequency, so a spectrogram shows exactly which band
    a codec or a resampler removed; the chord is a steady musical sound.
    """
    t = torch.arange(int(seconds * sample_rate), dtype=torch.float64) / sample_rate
    top = min(3800.0, 0.45 * sample_rate)
    # Instantaneous frequency 200 + (top - 200) * t / seconds: a linear sweep.
    chirp = torch.sin(2 * math.pi * (200 * t + (top - 200) / (2 * seconds) * t**2))
    chord = sum(torch.sin(2 * math.pi * f * t) for f in (261.6, 329.6, 392.0)) / 3
    return (0.7 * torch.stack([chirp, chord])).float()


def ranges(start: float = 0.5, stop: float = 0.75) -> dict[str, Any]:
    """`get_samples_played_in_range` returns only the samples between two times.

    The result is an AudioSamples: data plus pts_seconds (when the first
    returned sample plays), duration_seconds and sample_rate. Seeking in a
    compressed file decodes from the nearest packet before `start`, then
    trims, so the range is sample-exact.
    """
    signal = test_signal()
    flac = enc.AudioEncoder(signal, sample_rate=16000).to_tensor("flac")
    decoder = dec.AudioDecoder(flac)
    part = decoder.get_samples_played_in_range(start, stop)
    rest = decoder.get_samples_played_in_range(start)  # stop=None: to the end
    whole = decoder.get_all_samples()
    first = round(start * 16000)
    meta = decoder.metadata
    return {
        "whole": whole.data,
        "part": part.data,
        "start": start,
        "facts": {
            "type": type(part).__name__,
            "is a torchcodec.AudioSamples": isinstance(part, tc.AudioSamples),
            "part.data.shape": tuple(part.data.shape),
            "part.pts_seconds": part.pts_seconds,
            "part.duration_seconds": part.duration_seconds,
            "part.sample_rate": part.sample_rate,
            "to the end: duration_seconds": rest.duration_seconds,
            "whole.data.shape": tuple(whole.data.shape),
            "part equals the same slice of the whole": bool(
                torch.equal(part.data, whole.data[:, first : first + part.data.shape[1]])
            ),
            "dtype (always float32 in [-1, 1])": str(part.data.dtype),
        },
        "metadata": [
            {"field": f.name, "value": str(getattr(meta, f.name))} for f in dataclasses.fields(meta)
        ],
        "named fields": {
            "is an AudioStreamMetadata": isinstance(meta, dec.AudioStreamMetadata),
            "codec": meta.codec,
            "sample_rate": meta.sample_rate,
            "num_channels": meta.num_channels,
            "sample_format": meta.sample_format,
            "duration_seconds": meta.duration_seconds,
            "duration_seconds_from_header": meta.duration_seconds_from_header,
            "begin_stream_seconds": meta.begin_stream_seconds,
            "time_base": str(meta.time_base),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(ranges())
