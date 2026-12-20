"""WavDecoder, to_file_like and the three destinations

From torch-tour torchcodec/02, Audio decoding and encoding. Runs on its own; needs torch, torchcodec.

Generated from src/torch_tour/ecosystem/torchcodec/t02_audio.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import io
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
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


def destinations(repeats: int = 20) -> dict[str, Any]:
    """Three ways out of an AudioEncoder and a fast path back in for WAV.

    to_file writes a path (format from the extension), to_tensor returns the
    bytes as a uint8 tensor, to_file_like writes into anything with write()
    and seek(). WavDecoder reads uncompressed WAV with its own parser instead
    of FFmpeg's machinery: same samples, much less overhead per file, but it
    cannot resample or remix and rejects anything that is not WAV.
    """
    signal = test_signal()
    encoder = enc.AudioEncoder(signal, sample_rate=16000)
    as_tensor = encoder.to_tensor("wav")
    # The format must be named for in-memory outputs: there is no extension.
    buffer = io.BytesIO()
    encoder.to_file_like(buffer, "wav")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "signal.wav"
        encoder.to_file(path)
        from_file = path.read_bytes()
    # Repeat to average out timer noise; per-file overhead is what matters
    # when a DataLoader opens thousands of short clips.
    timings = {}
    for name, cls in (("WavDecoder", dec.WavDecoder), ("AudioDecoder", dec.AudioDecoder)):
        start = time.perf_counter()
        for _ in range(repeats):
            samples = cls(as_tensor).get_all_samples()
        timings[f"{name} (ms per file)"] = round(1000 * (time.perf_counter() - start) / repeats, 3)
    wav = dec.WavDecoder(as_tensor)
    try:
        dec.WavDecoder(encoder.to_tensor("flac"))
        refused = "accepted"
    except RuntimeError as err:
        refused = str(err).strip().splitlines()[-1][-60:]
    return {
        "same bytes from to_tensor, to_file_like and to_file": (
            bytes(as_tensor.numpy()) == buffer.getvalue() == from_file
        ),
        "wav bytes": as_tensor.numel(),
        **timings,
        "WavDecoder equals AudioDecoder": bool(
            torch.equal(
                wav.get_all_samples().data, dec.AudioDecoder(as_tensor).get_all_samples().data
            )
        ),
        "WavDecoder range [0.25, 0.5) shape": tuple(
            wav.get_samples_played_in_range(0.25, 0.5).data.shape
        ),
        "WavDecoder.metadata.sample_format": wav.metadata.sample_format,
        "last decoded shape": tuple(samples.data.shape),
        "WavDecoder on a FLAC file": refused,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(destinations())
