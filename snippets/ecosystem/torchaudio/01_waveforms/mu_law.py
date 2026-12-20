"""Mu-law companding

From torch-tour torchaudio/01, Waveforms, I/O bridge and resampling. Runs on its own; needs torch, torchaudio.

Generated from src/torch_tour/ecosystem/torchaudio/t01_waveforms.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torchaudio.functional as F
import torchaudio.transforms as T


def mu_law(quantization_channels: int = 256) -> dict[str, Any]:
    """8-bit telephone-style quantization: mu-law against plain linear steps.

    Mu-law spends its levels logarithmically, many near zero and few near
    full scale, which suits audio whose quiet parts matter as much as the
    loud ones. With the same number of levels it keeps a quiet signal far
    cleaner than linear quantization does. WaveNet-style models predict
    these 256 classes instead of a continuous value.
    """
    t = torch.arange(16000) / 16000
    # A loud tone followed by a quiet one (-40 dB).
    wave = torch.cat(
        [
            0.9 * torch.sin(2 * math.pi * 220 * t[:8000]),
            0.009 * torch.sin(2 * math.pi * 220 * t[8000:]),
        ]
    )
    codes = F.mu_law_encoding(wave, quantization_channels)
    back = F.mu_law_decoding(codes, quantization_channels)
    # Linear quantization to the same number of levels over [-1, 1].
    step = 2 / (quantization_channels - 1)
    linear = ((wave + 1) / step).round() * step - 1
    quiet = slice(8000, None)

    def snr(ref: torch.Tensor, out: torch.Tensor) -> float:
        noise = (ref - out).pow(2).sum()
        return (
            math.inf if noise == 0 else round(float(10 * torch.log10(ref.pow(2).sum() / noise)), 2)
        )

    grid = torch.linspace(-1, 1, 401)
    return {
        "curve x": grid,
        "curve": F.mu_law_decoding(
            F.mu_law_encoding(grid, quantization_channels), quantization_channels
        ),
        "linear curve": ((grid + 1) / step).round() * step - 1,
        "facts": {
            "codes dtype, range": f"{codes.dtype}, {int(codes.min())} .. {int(codes.max())}",
            "SNR loud part, mu-law (dB)": snr(wave[:8000], back[:8000]),
            "SNR loud part, linear (dB)": snr(wave[:8000], linear[:8000]),
            "SNR quiet part, mu-law (dB)": snr(wave[quiet], back[quiet]),
            "SNR quiet part, linear (dB)": snr(wave[quiet], linear[quiet]),
            "transforms agree with functional": bool(
                torch.equal(T.MuLawEncoding(quantization_channels)(wave), codes)
                and torch.equal(T.MuLawDecoding(quantization_channels)(codes), back)
            ),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(mu_law())
