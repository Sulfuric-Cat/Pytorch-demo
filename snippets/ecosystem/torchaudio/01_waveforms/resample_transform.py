"""Resample (transform) caches its kernel

From torch-tour torchaudio/01, Waveforms, I/O bridge and resampling. Runs on its own; needs torch, torchaudio.

Generated from src/torch_tour/ecosystem/torchaudio/t01_waveforms.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
import time
from typing import Any

import torch
import torchaudio.functional as F
import torchaudio.transforms as T


def chirp(
    seconds: float = 1.0, sample_rate: int = 16000, f0: float = 50.0, f1: float | None = None
):
    """A linear sweep from f0 to f1 (default: just below Nyquist), shape (1, samples)."""
    f1 = f1 if f1 is not None else 0.48 * sample_rate
    t = torch.arange(int(seconds * sample_rate), dtype=torch.float64) / sample_rate
    phase = 2 * math.pi * (f0 * t + (f1 - f0) / (2 * seconds) * t**2)
    return (0.8 * torch.sin(phase)).float().unsqueeze(0)


def resample_transform(repeats: int = 5) -> dict[str, Any]:
    """transforms.Resample builds the filter once; functional.resample rebuilds it each call.

    Same numbers either way. In a data pipeline that resamples every clip
    from the same rate, keep one Resample module. The kaiser method takes
    a `beta` that trades stop-band attenuation for transition width.
    """
    wave = chirp(1.0, 48000)
    # The kernel depends only on the two rates, so the module computes it here, once.
    module = T.Resample(48000, 16000)
    start = time.perf_counter()
    for _ in range(repeats):
        functional = F.resample(wave, 48000, 16000)
    functional_ms = 1000 * (time.perf_counter() - start) / repeats
    start = time.perf_counter()
    for _ in range(repeats):
        transformed = module(wave)
    module_ms = 1000 * (time.perf_counter() - start) / repeats
    # beta=14.77 is the value librosa's "kaiser_best" uses.
    kaiser = F.resample(wave, 48000, 16000, resampling_method="sinc_interp_kaiser", beta=14.77)
    return {
        "functional.resample (ms per call)": round(functional_ms, 2),
        "transforms.Resample (ms per call)": round(module_ms, 2),
        "max difference between the two": float((functional - transformed).abs().max()),
        "kernel buffer shape": tuple(module.kernel.shape),
        "output shape": tuple(transformed.shape),
        "kaiser vs hann max difference": round(float((kaiser - functional).abs().max()), 4),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(resample_transform())
