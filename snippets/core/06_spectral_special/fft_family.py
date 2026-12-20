"""The transform family: shapes, dtypes and inverses

From torch-tour core/06, FFT, signal windows and special functions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t06_spectral_special.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

FFT = torch.fft


def fft_family() -> list[dict[str, Any]]:
    """Every forward/inverse pair of `torch.fft`, with a round trip.

    The naming is a grid: plain (`fft`), real-input (`rfft`), Hermitian-input
    (`hfft`); then 1-D, 2-D (`...2`) and n-D (`...n`); each with an inverse.
    """
    g = torch.Generator().manual_seed(0)
    real = torch.randn(4, 6, 8, dtype=torch.float64, generator=g)
    odd = torch.randn(4, 6, 7, dtype=torch.float64, generator=g)
    compl = torch.complex(real, torch.randn(4, 6, 8, dtype=torch.float64, generator=g))
    shape2, shape3 = (6, 8), (4, 6, 8)

    # name -> (input, forward, inverse, note)
    pairs: dict[str, tuple[torch.Tensor, Callable, Callable, str]] = {
        "fft / ifft": (compl, FFT.fft, FFT.ifft, "complex in, complex out, last dim"),
        "rfft / irfft": (
            real,
            FFT.rfft,
            FFT.irfft,
            "real in; keeps n // 2 + 1 frequencies",
        ),
        "rfft / irfft(n=7), odd length": (
            odd,
            FFT.rfft,
            # irfft cannot know whether the signal had 6 or 7 samples: both
            # give 4 frequencies. It assumes even, so pass n for odd lengths.
            lambda x: FFT.irfft(x, n=7),
            "pass n: an odd length cannot be inferred",
        ),
        "ihfft / hfft": (
            real,
            FFT.ihfft,
            lambda x: FFT.hfft(x, n=8),
            "hfft: half of a Hermitian spectrum in, real out",
        ),
        "fft2 / ifft2": (compl, FFT.fft2, FFT.ifft2, "last two dims"),
        "rfft2 / irfft2": (real, FFT.rfft2, lambda x: FFT.irfft2(x, s=shape2), "real images"),
        "ihfft2 / hfft2": (real, FFT.ihfft2, lambda x: FFT.hfft2(x, s=shape2), ""),
        "fftn / ifftn": (compl, FFT.fftn, FFT.ifftn, "all dims (or dim=...)"),
        "rfftn / irfftn": (real, FFT.rfftn, lambda x: FFT.irfftn(x, s=shape3), "real volumes"),
        "ihfftn / hfftn": (real, FFT.ihfftn, lambda x: FFT.hfftn(x, s=shape3), ""),
    }
    rows = []
    for name, (x, forward, inverse, note) in pairs.items():
        transformed = forward(x)
        back = inverse(transformed)
        rows.append(
            {
                "pair": name,
                "input": f"{tuple(x.shape)} {str(x.dtype).removeprefix('torch.')}",
                "transformed": f"{tuple(transformed.shape)} "
                f"{str(transformed.dtype).removeprefix('torch.')}",
                "round trip error": float((back - x).abs().max()),
                "note": note,
            }
        )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(fft_family())
