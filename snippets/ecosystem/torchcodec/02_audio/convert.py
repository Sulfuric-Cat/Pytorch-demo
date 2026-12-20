"""Resampling and remixing while decoding or encoding

From torch-tour torchcodec/02, Audio decoding and encoding. Runs on its own; needs torch, torchcodec.

Generated from src/torch_tour/ecosystem/torchcodec/t02_audio.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
import tempfile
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


def spectrogram_db(wave: torch.Tensor, n_fft: int = 512, hop: int = 128) -> torch.Tensor:
    """Magnitude STFT in dB (frequency bins, frames), floored at -100 dB for display."""
    window = torch.hann_window(n_fft, dtype=wave.dtype)
    spec = torch.stft(wave, n_fft, hop, window=window, return_complex=True).abs()
    return 20 * torch.log10(spec.clamp_min(1e-5))


def convert(sample_rate: int = 8000, num_channels: int = 1) -> dict[str, Any]:
    """`sample_rate=` and `num_channels=` convert inside FFmpeg (libswresample).

    The decoder takes them as constructor arguments, the encoder per call
    (the output file then has that rate and layout). Downsampling removes
    everything above the new Nyquist frequency (half the rate): in the
    spectrogram the top of the chirp disappears instead of folding back.
    """
    signal = test_signal()
    wav = enc.AudioEncoder(signal, sample_rate=16000).to_tensor("wav")
    converted = dec.AudioDecoder(wav, sample_rate=sample_rate, num_channels=num_channels)
    out = converted.get_all_samples()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "small.flac"
        # The extension picks the format; the arguments pick rate and layout.
        enc.AudioEncoder(signal, sample_rate=16000).to_file(
            path, sample_rate=sample_rate, num_channels=num_channels
        )
        on_disk = dec.AudioDecoder(path).metadata
        file_bytes = path.stat().st_size
    # FFmpeg downmixes stereo to mono as (L + R) / sqrt(2), not as the mean,
    # which keeps the power of uncorrelated channels.
    mono = dec.AudioDecoder(wav, num_channels=1).get_all_samples().data[0].double()
    total = signal.double().sum(0)
    gain = float((mono * total).sum() / (total * total).sum())
    return {
        "original": signal,
        "converted": out.data,
        "sample_rate": out.sample_rate,
        # The same STFT size on both, so a bin covers rate / 512 Hz.
        "spectrogram before": spectrogram_db(signal[0]),
        "spectrogram after": spectrogram_db(out.data[0]),
        "facts": {
            "decoded shape": tuple(out.data.shape),
            "decoded sample_rate": out.sample_rate,
            "duration unchanged (s)": out.duration_seconds,
            "file written with to_file: rate, channels": (
                f"{on_disk.sample_rate} Hz, {on_disk.num_channels} ch"
            ),
            "file bytes": file_bytes,
            "stereo to mono gain per channel": round(gain, 4),
            "1 / sqrt(2)": round(1 / math.sqrt(2), 4),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(convert())
