"""Filter banks and the DCT

From torch-tour torchaudio/02, Spectral features. Runs on its own; needs torch, torchaudio.

Generated from src/torch_tour/ecosystem/torchaudio/t02_features.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchaudio.functional as F

RATE = 16000


def filterbanks(n_mels: int = 16, mel_scale: str = "htk", norm: str = "none") -> dict[str, Any]:
    """The matrices behind MelScale, LFCC and MFCC, drawn.

    Each column of a filter bank is one triangular filter over the STFT
    bins. "htk" and "slaney" are two definitions of the mel scale (slaney is
    linear below 1 kHz); norm="slaney" divides each filter by its width so
    wide high filters do not collect more energy than narrow low ones. The
    DCT matrix's rows are cosines: row k measures the k-th "ripple" of the
    log-mel envelope.
    """
    n_freqs = 257
    freqs = torch.linspace(0, RATE / 2, n_freqs)
    mel = F.melscale_fbanks(
        n_freqs,
        0.0,
        RATE / 2,
        n_mels,
        RATE,
        norm=None if norm == "none" else norm,
        mel_scale=mel_scale,
    )
    linear = F.linear_fbanks(n_freqs, 0.0, RATE / 2, n_mels, RATE)
    dct = F.create_dct(n_mfcc=12, n_mels=n_mels, norm="ortho")
    # Where each filter peaks: the spacing grows with frequency on the mel scale.
    centres = freqs[mel.argmax(0)]
    return {
        "freqs": freqs,
        "mel": mel,
        "linear": linear,
        "dct": dct.T,
        "facts": {
            "melscale_fbanks shape (n_freqs, n_mels)": tuple(mel.shape),
            "linear_fbanks shape": tuple(linear.shape),
            "create_dct shape (n_mels, n_mfcc)": tuple(dct.shape),
            "mel filter centres (Hz)": [round(float(c)) for c in centres],
            "DCT (ortho) is orthonormal": bool(
                torch.allclose(dct.T @ dct, torch.eye(12), atol=1e-5)
            ),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(filterbanks())
