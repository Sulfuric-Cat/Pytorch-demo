"""Window functions of the torch namespace

From torch-tour core/06, FFT, signal windows and special functions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t06_spectral_special.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch

WIN = torch.signal.windows


def window_functions(length: int = 32, beta: float = 12.0) -> dict[str, Any]:
    """The five windows that live next to `stft`, in their periodic and symmetric forms.

    A window fades a slice of signal to zero at both ends, so the FFT does not
    see a jump where the slice wraps around.
    """
    periodic = {
        "hann_window": torch.hann_window(length),
        "hamming_window": torch.hamming_window(length),
        "blackman_window": torch.blackman_window(length),
        "bartlett_window": torch.bartlett_window(length),
        # kaiser_window only accepts beta together with periodic.
        "kaiser_window": torch.kaiser_window(length, periodic=True, beta=beta),
    }
    symmetric = torch.hann_window(length, periodic=False)
    # periodic=True returns the first `length` points of a symmetric window of
    # length + 1: the missing endpoint is the first point of the next period.
    longer = torch.hann_window(length + 1, periodic=False)
    hop = length // 2
    overlap_added = periodic["hann_window"][:hop] + periodic["hann_window"][hop:]
    return {
        "windows": periodic,
        "hann_window(periodic=False)": symmetric,
        "periodic == symmetric of length + 1 without its last point": bool(
            torch.allclose(periodic["hann_window"], longer[:-1])
        ),
        "symmetric window is a palindrome": bool(torch.allclose(symmetric, symmetric.flip(0))),
        # Half-overlapping periodic Hann windows sum to exactly 1: every sample
        # of the signal gets the same total weight.
        "periodic Hann at 50% overlap sums to": [
            round(float(overlap_added.min()), 6),
            round(float(overlap_added.max()), 6),
        ],
        # torch.signal.windows has the same windows with sym instead of periodic.
        "hann_window(n) == signal.windows.hann(n, sym=False)": bool(
            torch.allclose(periodic["hann_window"], WIN.hann(length, sym=False))
        ),
        "kaiser_window(n, beta) == signal.windows.kaiser(n, beta, sym=False)": bool(
            torch.allclose(
                periodic["kaiser_window"], WIN.kaiser(length, beta=beta, sym=False), atol=1e-6
            )
        ),
        "default dtype": str(periodic["hann_window"].dtype),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(window_functions())
