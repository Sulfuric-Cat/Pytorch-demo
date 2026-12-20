"""Reverb by convolution, and noise at a chosen SNR

From torch-tour torchaudio/03, Filters, effects and augmentation. Runs on its own; needs torch, torchaudio.

Generated from src/torch_tour/ecosystem/torchaudio/t03_filters_effects.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
import time
from typing import Any

import torch
import torchaudio.functional as F
import torchaudio.transforms as T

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


def reverb_and_noise(rt60: float = 0.6, snr_db: float = 10.0, seed: int = 0) -> dict[str, Any]:
    """A room is (to first order) a linear filter: convolve with its impulse response.

    The synthetic impulse response is noise decaying by 60 dB in `rt60`
    seconds, like late reverberation. convolve works in the time domain and
    costs O(N * M); fftconvolve multiplies spectra and costs O(N log N), so
    it wins for long responses. add_noise scales the noise to hit the SNR
    exactly; SNR is a tensor so each item of a batch can have its own.
    """
    g = torch.Generator().manual_seed(seed)
    dry = music(1.0)
    length = int(rt60 * RATE)
    t = torch.arange(length) / RATE
    ir = torch.randn(length, generator=g) * torch.exp(-6.91 * t / rt60)  # 6.91 = ln(1000): -60 dB
    ir[0] = 1.0  # the direct sound
    ir = (ir / ir.norm()).unsqueeze(0)
    start = time.perf_counter()
    wet_fft = F.fftconvolve(dry, ir)
    fft_ms = 1000 * (time.perf_counter() - start)
    short = ir[:, :2000]
    start = time.perf_counter()
    direct = F.convolve(dry, short)
    direct_ms = 1000 * (time.perf_counter() - start)
    same = torch.allclose(direct, F.fftconvolve(dry, short), atol=1e-4)
    wet = wet_fft[:, : dry.shape[-1]]
    wet = 0.8 * wet / wet.abs().max()
    noise = torch.randn(1, wet.shape[-1], generator=g)
    noisy = F.add_noise(wet, noise, torch.tensor([snr_db]))
    measured = 10 * torch.log10(wet.pow(2).sum() / (noisy - wet).pow(2).sum())
    noisy_t = T.AddNoise()(wet, noise, torch.tensor([snr_db]))
    return {
        "impulse response": ir[0],
        "waves": {
            "dry": dry[0],
            "reverberant": wet[0],
            f"reverberant + noise at {snr_db:g} dB": noisy[0],
        },
        "facts": {
            "impulse response length": length,
            "fftconvolve output length (N + M - 1)": wet_fft.shape[-1],
            "convolve == fftconvolve (2000-tap response)": bool(same),
            f"fftconvolve with {length} taps (ms)": round(fft_ms, 2),
            "convolve with 2000 taps (ms)": round(direct_ms, 2),
            "mode='same' keeps the input length": tuple(T.FFTConvolve(mode="same")(dry, ir).shape),
            "T.Convolve(mode='valid') length (N - M + 1)": T.Convolve(mode="valid")(
                dry, short
            ).shape[-1],
            "measured SNR (dB)": round(float(measured), 3),
            "AddNoise transform == add_noise": bool(torch.allclose(noisy, noisy_t)),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(reverb_and_noise())
