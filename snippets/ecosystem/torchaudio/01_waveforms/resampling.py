"""Resampling and aliasing

From torch-tour torchaudio/01, Waveforms, I/O bridge and resampling. Runs on its own; needs torch, torchaudio.

Generated from src/torch_tour/ecosystem/torchaudio/t01_waveforms.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torchaudio.functional as F


def chirp(
    seconds: float = 1.0, sample_rate: int = 16000, f0: float = 50.0, f1: float | None = None
):
    """A linear sweep from f0 to f1 (default: just below Nyquist), shape (1, samples)."""
    f1 = f1 if f1 is not None else 0.48 * sample_rate
    t = torch.arange(int(seconds * sample_rate), dtype=torch.float64) / sample_rate
    phase = 2 * math.pi * (f0 * t + (f1 - f0) / (2 * seconds) * t**2)
    return (0.8 * torch.sin(phase)).float().unsqueeze(0)


def spectrogram_db(wave: torch.Tensor, n_fft: int = 256, hop: int = 64) -> torch.Tensor:
    """|STFT| in dB of the first channel, (bins, frames), floored at -100 dB for display."""
    window = torch.hann_window(n_fft, dtype=wave.dtype)
    spec = torch.stft(
        wave.reshape(-1, wave.shape[-1])[0], n_fft, hop, window=window, return_complex=True
    )
    return 20 * torch.log10(spec.abs().clamp_min(1e-5))


def resampling(
    new_rate: int = 6000,
    lowpass_filter_width: int = 6,
    rolloff: float = 0.99,
    method: str = "sinc_interp_hann",
) -> dict[str, Any]:
    """Downsample a 50 Hz to 7.7 kHz sweep from 16 kHz, properly and naively.

    A sampled signal cannot hold frequencies above half its rate (Nyquist).
    Keeping every k-th sample (or interpolating without a filter) folds
    those frequencies back as false tones: aliasing, visible as a second,
    descending sweep. resample() low-pass filters first. `rolloff` sets the
    cutoff as a fraction of the new Nyquist; `lowpass_filter_width` the
    filter length (sharper and slower when larger); `method` the window.
    """
    sample_rate = 16000
    sweep = chirp(1.0, sample_rate)
    proper = F.resample(sweep, sample_rate, new_rate, lowpass_filter_width, rolloff, method)
    # Naive: linear interpolation at the new sample times, no low-pass filter.
    positions = torch.arange(0, sweep.shape[-1] - 1, sample_rate / new_rate)
    low = positions.floor().long()
    frac = positions - low
    naive = (sweep[0, low] * (1 - frac) + sweep[0, low + 1] * frac).unsqueeze(0)
    # In the last 40 % of the sweep the input is above the new Nyquist, so an
    # ideal resampler outputs silence there; whatever remains is aliasing.
    tail = slice(int(0.6 * proper.shape[-1]), None)
    return {
        "input": spectrogram_db(sweep),
        "resample()": spectrogram_db(proper),
        "naive interpolation": spectrogram_db(naive),
        "new_rate": new_rate,
        "waves": {"resample()": proper[0], "naive interpolation": naive[0]},
        "facts": {
            "input samples": sweep.shape[-1],
            "output samples": proper.shape[-1],
            "new Nyquist (Hz)": new_rate / 2,
            "RMS where input > new Nyquist, resample()": round(
                float(proper[0, tail].pow(2).mean().sqrt()), 4
            ),
            "same region, naive": round(float(naive[0, tail].pow(2).mean().sqrt()), 4),
            "input RMS": round(float(sweep.pow(2).mean().sqrt()), 4),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(resampling())
