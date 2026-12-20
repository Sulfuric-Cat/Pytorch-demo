"""torch.signal.windows: every window and its spectrum

From torch-tour core/06, FFT, signal windows and special functions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t06_spectral_special.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch

FFT = torch.fft


WIN = torch.signal.windows


def all_windows(
    length: int, beta: float = 12.0, std: float = 0.15, tau: float = 0.3
) -> dict[str, torch.Tensor]:
    """The eleven windows of `torch.signal.windows` at one length."""
    kw = {"dtype": torch.float64}
    return {
        "bartlett": WIN.bartlett(length, **kw),  # a triangle
        "blackman": WIN.blackman(length, **kw),
        "cosine": WIN.cosine(length, **kw),  # half a sine period
        # exponential and gaussian take their width in samples; here it is given
        # as a fraction of the window length so that it scales with `length`.
        "exponential": WIN.exponential(length, tau=tau * length, **kw),
        "gaussian": WIN.gaussian(length, std=std * length, **kw),
        # general_cosine sums cosines with the given coefficients: these five
        # are the "flat top" window, used to read amplitudes accurately.
        "general_cosine": WIN.general_cosine(
            length, a=[0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368], **kw
        ),
        # general_hamming(alpha) = alpha - (1 - alpha) cos(...): 0.5 is Hann, 0.54 Hamming.
        "general_hamming": WIN.general_hamming(length, alpha=0.7, **kw),
        "hamming": WIN.hamming(length, **kw),
        "hann": WIN.hann(length, **kw),
        # kaiser's beta slides between a rectangle (0) and a narrow bell (large).
        "kaiser": WIN.kaiser(length, beta=beta, **kw),
        "nuttall": WIN.nuttall(length, **kw),
    }


def signal_windows(
    length: int = 64, beta: float = 12.0, std: float = 0.15, tau: float = 0.3
) -> dict[str, Any]:
    """All eleven windows with the two numbers that characterise their spectra.

    The spectrum of a window is what a pure tone turns into after windowing. A
    wide main lobe blurs neighbouring frequencies together; high side lobes let
    a strong tone hide a weak one far away. Every window trades one for the other.
    """
    windows = all_windows(length, beta=beta, std=std, tau=tau)
    # Zero-padding the FFT samples the window's continuous spectrum densely.
    padded = 64 * length
    # Frequency in units of FFT bins of a length-`length` transform.
    bins = torch.arange(padded // 2 + 1, dtype=torch.float64) / 64
    spectra, table = {}, []
    for name, window in windows.items():
        magnitude = FFT.rfft(window, n=padded).abs()
        decibels = 20 * torch.log10(magnitude / magnitude.max() + 1e-12)
        spectra[name] = decibels
        # The main lobe ends at the first local minimum of the spectrum. The
        # search starts once the spectrum has dropped 6 dB, so that ripple on
        # a flat top is not mistaken for the end of the lobe.
        below = (decibels < -6).nonzero()
        start = int(below[0]) if below.numel() else decibels.numel() - 1
        rising = (decibels[start + 1 :] > decibels[start:-1]).nonzero()
        if rising.numel():
            null = start + int(rising[0])
            main_lobe = round(2 * float(bins[null]), 2)
            side_lobe = round(float(decibels[null:].max()), 1)
        else:
            # A spectrum that only ever falls has no side lobes at all.
            main_lobe, side_lobe = None, None
        table.append(
            {
                "window": name,
                "main lobe width (bins)": main_lobe,
                "highest side lobe (dB)": side_lobe,
                # The mean of the window: how much of a tone's amplitude survives.
                "coherent gain": round(float(window.mean()), 3),
            }
        )
    return {"windows": windows, "spectra (dB)": spectra, "bins": bins, "table": table}


if __name__ == "__main__":
    from pprint import pprint

    pprint(signal_windows())
