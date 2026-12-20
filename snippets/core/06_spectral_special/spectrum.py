"""Spectrum of a mixed signal

From torch-tour core/06, FFT, signal windows and special functions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t06_spectral_special.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch

FFT = torch.fft


def spectrum(
    f1: float = 5.0,
    f2: float = 12.0,
    amplitude2: float = 0.5,
    noise: float = 0.2,
    sample_rate: int = 128,
    seconds: float = 2.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Two sine waves plus noise, and what `rfft` makes of them.

    In time the mixture is unreadable; in frequency each sine is one spike
    whose height is its amplitude. Frequencies that do not fall exactly on a
    bin (try 5.25 Hz) smear over the neighbouring bins: spectral leakage.
    """
    g = torch.Generator().manual_seed(seed)
    n = int(sample_rate * seconds)
    t = torch.arange(n, dtype=torch.float64) / sample_rate
    signal = torch.sin(2 * torch.pi * f1 * t) + amplitude2 * torch.sin(2 * torch.pi * f2 * t)
    signal = signal + noise * torch.randn(n, dtype=torch.float64, generator=g)

    # rfft returns only the n // 2 + 1 non-negative frequencies: for a real
    # signal the negative half is the mirror image and carries no information.
    coefficients = FFT.rfft(signal)
    frequency = FFT.rfftfreq(n, d=1 / sample_rate)
    # Dividing by n / 2 turns the magnitude of a bin into the amplitude of the
    # sine it represents (the energy is split between +f and -f).
    amplitude = coefficients.abs() / (n / 2)
    strongest = amplitude[1:].topk(2).indices + 1  # skip bin 0, the mean
    return {
        "time": t,
        "signal": signal,
        "frequency": frequency,
        "amplitude": amplitude,
        "two strongest frequencies (Hz)": sorted(frequency[strongest].tolist()),
        "their amplitudes": [round(float(amplitude[i]), 3) for i in sorted(strongest.tolist())],
        "samples": n,
        "rfft output length (n // 2 + 1)": coefficients.numel(),
        # One bin is 1 / duration wide: a longer recording resolves finer frequencies.
        "bin spacing (Hz)": float(frequency[1]),
        # The highest frequency a sampled signal can hold is half the sample rate.
        "highest frequency (Nyquist, Hz)": float(frequency[-1]),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(spectrum())
