"""Gain, decibels, dither and pre-emphasis

From torch-tour torchaudio/01, Waveforms, I/O bridge and resampling. Runs on its own; needs torch, torchaudio.

Generated from src/torch_tour/ecosystem/torchaudio/t01_waveforms.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torchaudio.functional as F
import torchaudio.transforms as T


def levels(gain_db: float = -6.0, top_db: float = 60.0) -> dict[str, Any]:
    """Small utilities that are easy to get subtly wrong by hand.

    - gain multiplies by 10 ** (dB / 20): -6 dB is about half the amplitude.
    - amplitude_to_DB uses multiplier 10 for power and 20 for amplitude and
      can clip everything more than `top_db` below the peak, which keeps
      log spectrograms from being dominated by near-silent bins.
    - dither rounds to the 16-bit grid after adding a small offset, meant to
      turn distortion that follows the signal into a constant hiss. The 2.11
      implementation is not textbook dither: "TPDF" adds a fixed triangular
      ramp (0 up to 1 step at mid-clip and back), "RPDF" one random constant,
      and "GPDF" changes one sample of its input in place, so it is not used.
    - preemphasis boosts high frequencies (y[n] = x[n] - 0.97 x[n-1]), as
      speech front ends do; deemphasis is its exact inverse.
    """
    t = torch.arange(16000) / 16000
    tone = 0.5 * torch.sin(2 * math.pi * 440 * t)
    louder = F.gain(tone, gain_db)
    power = torch.tensor([1.0, 0.1, 1e-3, 1e-6, 1e-9])
    db = F.amplitude_to_DB(power, multiplier=10.0, amin=1e-10, db_multiplier=0.0)
    # top_db works on batches of spectrograms: it needs at least (..., freq, time).
    clipped = F.amplitude_to_DB(power.reshape(1, 1, 5), 10.0, 1e-10, 0.0, top_db=top_db).flatten()
    back = F.DB_to_amplitude(db, ref=1.0, power=1.0)
    # dither is for audio about to be stored as 16-bit integers. It expects
    # (channels, time) and draws from torch's global generator (no generator
    # argument), so it runs inside fork_rng to leave the caller's state alone.
    with torch.random.fork_rng():
        torch.manual_seed(0)
        stereo = tone.unsqueeze(0)
        dithered = {kind: F.dither(stereo, density_function=kind) for kind in ("TPDF", "RPDF")}
        shaped = F.dither(stereo, noise_shaping=True)
    emphasised = F.preemphasis(tone.unsqueeze(0), coeff=0.97)
    restored = F.deemphasis(emphasised, coeff=0.97)
    noise = torch.randn(16000, generator=torch.Generator().manual_seed(0)) * 0.1
    # Energy per frequency band: flat for white noise, tilted up after pre-emphasis.
    bands = {
        "white noise": _band_energy(noise),
        "after Preemphasis": _band_energy(T.Preemphasis(0.97)(noise.unsqueeze(0))[0]),
    }
    return {
        "facts": {
            f"gain({gain_db} dB) amplitude ratio": round(
                float(louder.abs().max() / tone.abs().max()), 4
            ),
            "10 ** (gain / 20)": round(10 ** (gain_db / 20), 4),
            "power -> dB": [round(v, 1) for v in db.tolist()],
            f"with top_db={top_db}": [round(v, 1) for v in clipped.tolist()],
            "DB_to_amplitude(dB, power=1) recovers power": bool(
                torch.allclose(back, power, rtol=1e-4)
            ),
            "AmplitudeToDB('magnitude') on 0.1": round(
                float(T.AmplitudeToDB("magnitude")(torch.tensor([0.1]))), 2
            ),
            "dither output lies on the 16-bit grid": all(
                bool(torch.allclose(d * 32768, (d * 32768).round(), atol=1e-3))
                for d in dithered.values()
            ),
            "added error RMS (TPDF, RPDF), in 16-bit steps": [
                round(float((d - stereo).pow(2).mean().sqrt() * 32768), 2)
                for d in dithered.values()
            ],
            "noise_shaping=True error RMS (16-bit steps)": round(
                float((shaped - stereo).pow(2).mean().sqrt() * 32768), 2
            ),
            "deemphasis(preemphasis(x)) == x": bool(
                torch.allclose(restored, tone.unsqueeze(0), atol=1e-4)
            ),
            "Deemphasis transform inverts too": bool(
                torch.allclose(T.Deemphasis(0.97)(emphasised), tone.unsqueeze(0), atol=1e-4)
            ),
        },
        "bands": bands,
    }


def _band_energy(wave: torch.Tensor, bands: int = 8) -> list[float]:
    """Energy of a 16 kHz signal in 8 equal bands up to Nyquist, in dB relative to the total."""
    spectrum = torch.fft.rfft(wave).abs().pow(2)
    chunks = spectrum[1:].chunk(bands)
    total = spectrum[1:].sum()
    return [round(float(10 * torch.log10(c.sum() / total)), 1) for c in chunks]


if __name__ == "__main__":
    from pprint import pprint

    pprint(levels())
