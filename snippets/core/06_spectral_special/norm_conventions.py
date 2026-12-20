"""Normalization conventions

From torch-tour core/06, FFT, signal windows and special functions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t06_spectral_special.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch

FFT = torch.fft


def norm_conventions(n: int = 64, seed: int = 0) -> list[dict[str, Any]]:
    """Where the factor 1/n goes: `norm="backward"`, `"ortho"` or `"forward"`.

    Pick one and use it for both directions. Mixing conventions between a
    forward and an inverse call scales the result by n or 1/n without any error.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, dtype=torch.float64, generator=g)
    energy = x.square().sum()
    rows = []
    for norm, forward_factor in (("backward", "1"), ("ortho", "1/sqrt(n)"), ("forward", "1/n")):
        spectrum_ = FFT.fft(x, norm=norm)
        rows.append(
            {
                "norm": norm,
                "forward scales by": forward_factor,
                # Bin 0 is the sum of the samples times the forward factor.
                "X[0] / sum(x)": float(spectrum_[0].real / x.sum()),
                # Parseval: only "ortho" preserves the energy of the signal.
                "sum|X|² / sum|x|²": float(spectrum_.abs().square().sum() / energy),
                "ifft(fft(x)) error with the same norm": float(
                    (FFT.ifft(spectrum_, norm=norm).real - x).abs().max()
                ),
            }
        )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(norm_conventions())
