"""Bit rate against size and fidelity

From torch-tour torchcodec/02, Audio decoding and encoding. Runs on its own; needs torch, torchcodec.

Generated from src/torch_tour/ecosystem/torchcodec/t02_audio.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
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


def align(reference: torch.Tensor, decoded: torch.Tensor, max_lag: int = 4000) -> dict[str, float]:
    """Find the delay of `decoded` against `reference` and the SNR once lined up.

    Lossy codecs may add silence at the start (encoder delay). Comparing
    sample by sample without lining up first would measure that shift, not
    the coding error. Cross-correlation through the FFT finds the shift.
    """
    a, b = reference.mean(0).double(), decoded.mean(0).double()
    n = a.numel() + b.numel()
    corr = torch.fft.irfft(torch.fft.rfft(b, n) * torch.fft.rfft(a, n).conj(), n)
    lags = torch.cat([torch.arange(max_lag + 1), torch.arange(-max_lag, 0)])
    lag = int(lags[torch.cat([corr[: max_lag + 1], corr[-max_lag:]]).argmax()])
    ref, out = (reference, decoded[:, lag:]) if lag >= 0 else (reference[:, -lag:], decoded)
    m = min(ref.shape[1], out.shape[1])
    ref, out = ref[:, :m].double(), out[:, :m].double()
    noise = (ref - out).pow(2).sum()
    snr = math.inf if noise == 0 else float(10 * torch.log10(ref.pow(2).sum() / noise))
    return {"lag (samples)": lag, "SNR (dB)": snr, "max abs error": float((ref - out).abs().max())}


def spectrogram_db(wave: torch.Tensor, n_fft: int = 512, hop: int = 128) -> torch.Tensor:
    """Magnitude STFT in dB (frequency bins, frames), floored at -100 dB for display."""
    window = torch.hann_window(n_fft, dtype=wave.dtype)
    spec = torch.stft(wave, n_fft, hop, window=window, return_complex=True).abs()
    return 20 * torch.log10(spec.clamp_min(1e-5))


def bit_rates(fmt: str = "mp3", sample_rate: int = 16000, seconds: float = 2.0) -> dict[str, Any]:
    """Sweep `bit_rate` for one lossy format and measure size and SNR.

    The encoder rounds `bit_rate` to a value it supports, so the actual
    size is the honest x axis. Waveform SNR is a crude quality measure:
    perceptual codecs keep what the ear notices, not the exact waveform.
    """
    signal = test_signal(seconds, sample_rate)
    encoder = enc.AudioEncoder(signal, sample_rate=sample_rate)
    rows: list[dict[str, Any]] = []
    images = {"input (left channel)": spectrogram_db(signal[0])}
    audio = {}
    for rate in (8_000, 16_000, 24_000, 32_000, 48_000, 64_000, 96_000, 128_000):
        try:
            data = encoder.to_tensor(fmt, bit_rate=rate)
        except RuntimeError as err:
            # Vorbis, for example, refuses very low rates for stereo input.
            rows.append({"bit_rate asked": rate, "error": str(err).strip().splitlines()[-1][-90:]})
            continue
        decoded = dec.AudioDecoder(data, sample_rate=sample_rate).get_all_samples().data
        match = align(signal, decoded)
        if rate in (16_000, 128_000):
            images[f"{fmt} at {rate // 1000} kbit/s"] = spectrogram_db(decoded[0])
            audio[f"{fmt} at {rate // 1000} kbit/s"] = data
        rows.append(
            {
                "bit_rate asked": rate,
                "bytes": data.numel(),
                "kbit/s actual": round(8 * data.numel() / seconds / 1000, 1),
                "SNR (dB)": round(match["SNR (dB)"], 2),
            }
        )
    return {
        "format": fmt,
        "rows": rows,
        "spectrograms": images,
        "audio": audio,
        "extent": (0.0, seconds, 0.0, sample_rate / 2),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(bit_rates())
