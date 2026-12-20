"""Frequency bins: fftfreq, rfftfreq, fftshift

From torch-tour core/06, FFT, signal windows and special functions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t06_spectral_special.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch

FFT = torch.fft


def frequency_bins(n: int = 8, sample_rate: float = 8.0) -> dict[str, Any]:
    """Which frequency each output element of an FFT stands for, and how to reorder them."""
    spacing = 1 / sample_rate
    bins = FFT.fftfreq(n, d=spacing)
    return {
        # fft output order: zero, the positive frequencies, then the negative
        # ones from most negative up to -1 bin.
        "fftfreq(n, d=1/sample_rate)": bins,
        # rfft keeps the non-negative half only (for even n the Nyquist bin
        # appears with a positive sign here).
        "rfftfreq(n, d=1/sample_rate)": FFT.rfftfreq(n, d=spacing),
        # fftshift rotates zero frequency to the middle, the order a plot wants.
        "fftshift(fftfreq)": FFT.fftshift(bins),
        # ifftshift undoes it. For odd n the two differ, so do not use fftshift twice.
        "ifftshift(fftshift(x)) == x": bool(torch.equal(FFT.ifftshift(FFT.fftshift(bins)), bins)),
        "fftshift(fftshift(x)) == x for n = 5": bool(
            torch.equal(FFT.fftshift(FFT.fftshift(torch.arange(5))), torch.arange(5))
        ),
        "fftshift(arange(5))": FFT.fftshift(torch.arange(5)),
        # In 2-D, shift only the frequency dims you mean to shift.
        "fftshift(arange(6).reshape(2, 3), dim=1)": FFT.fftshift(
            torch.arange(6).reshape(2, 3), dim=1
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(frequency_bins())
