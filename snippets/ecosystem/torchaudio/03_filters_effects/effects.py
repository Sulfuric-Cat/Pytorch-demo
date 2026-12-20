"""Effects: overdrive, phaser, flanger, contrast, dcshift

From torch-tour torchaudio/03, Filters, effects and augmentation. Runs on its own; needs torch, torchaudio.

Generated from src/torch_tour/ecosystem/torchaudio/t03_filters_effects.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torchaudio.functional as F

RATE = 16000


def music(seconds: float = 2.0, seed: int = 0) -> torch.Tensor:
    """A test signal with something for every effect, shape (1, samples), peak 0.8.

    Plucked notes of an arpeggio (sharp attacks show reverb tails and
    flanging), with harmonics up to a few kHz (filters have something to
    remove) and a little noise.
    """
    g = torch.Generator().manual_seed(seed)
    n = int(seconds * RATE)
    t = torch.arange(n, dtype=torch.float64) / RATE
    wave = torch.zeros(n, dtype=torch.float64)
    notes = (220.0, 277.2, 329.6, 440.0, 329.6, 277.2, 220.0, 164.8)
    step = n // len(notes)
    k = torch.arange(1, 9, dtype=torch.float64).unsqueeze(1)
    for i, f in enumerate(notes):
        local = t[: n - i * step]
        # Harmonics fall off as 1/k; each note decays exponentially (a pluck).
        note = (torch.sin(2 * math.pi * f * k * local) / k).sum(0) * torch.exp(-local * 4)
        wave[i * step :] += note
    wave += 0.01 * torch.randn(n, generator=g, dtype=torch.float64)
    return (0.8 * wave / wave.abs().max()).float().unsqueeze(0)


def effects(effect: str = "overdrive", amount: float = 0.5) -> dict[str, Any]:
    """One effect at a time on the plucked arpeggio; `amount` (0 to 1) scales its main knob.

    overdrive clips softly (adds odd harmonics), contrast boosts quiet parts
    with a sine-shaped curve, phaser and flanger mix the signal with a
    delayed copy whose delay is modulated by a low-frequency oscillator,
    dcshift adds a constant offset with an optional limiter.
    """
    wave = music()
    if effect == "overdrive":
        out = F.overdrive(wave, gain=5 + 45 * amount, colour=20)
    elif effect == "phaser":
        out = F.phaser(
            wave,
            RATE,
            gain_in=0.4,
            gain_out=0.74,
            delay_ms=1 + 4 * amount,
            decay=0.4,
            mod_speed=0.5,
        )
    elif effect == "flanger":
        out = F.flanger(wave, RATE, delay=0, depth=1 + 9 * amount, regen=0, width=71, speed=0.5)
    elif effect == "contrast":
        out = F.contrast(wave, enhancement_amount=100 * amount)
    elif effect == "dcshift":
        # With limiter_gain set, peaks that would exceed 1 are limited instead of clipped.
        out = F.dcshift(wave, shift=amount * 0.5, limiter_gain=0.05)
    else:
        raise ValueError(f"unknown effect {effect!r}")
    return {
        "effect": effect,
        "waves": {"input": wave[0], effect: out[0]},
        "spectrograms": {"input": _spec_db(wave), effect: _spec_db(out)},
        "facts": {
            "input peak": round(float(wave.abs().max()), 3),
            "output peak": round(float(out.abs().max()), 3),
            "output mean (DC)": round(float(out.mean()), 4),
            "output shape": tuple(out.shape),
        },
    }


def _spec_db(wave: torch.Tensor, n_fft: int = 512) -> torch.Tensor:
    window = torch.hann_window(n_fft)
    spec = torch.stft(wave[0], n_fft, n_fft // 4, window=window, return_complex=True).abs()
    return 20 * torch.log10(spec.clamp_min(1e-5))


if __name__ == "__main__":
    from pprint import pprint

    pprint(effects())
