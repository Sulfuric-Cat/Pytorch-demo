"""Pitch, centroid, deltas and normalisation

From torch-tour torchaudio/02, Spectral features. Runs on its own; needs torch, torchaudio.

Generated from src/torch_tour/ecosystem/torchaudio/t02_features.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torchaudio.functional as F
import torchaudio.transforms as T

RATE = 16000


def voice(seconds: float = 1.5, sample_rate: int = RATE, seed: int = 0) -> torch.Tensor:
    """A voice-like test signal, shape (1, samples).

    A harmonic tone whose pitch glides from 120 to 220 Hz (like intonation),
    shaped by two resonances (like vowel formants), switched on and off in
    three "syllables", with a short noise burst (like a fricative) and
    silence at both ends.
    """
    g = torch.Generator().manual_seed(seed)
    n = int(seconds * sample_rate)
    t = torch.arange(n, dtype=torch.float64) / sample_rate
    f0 = 120 + 100 * t / seconds
    phase = 2 * math.pi * torch.cumsum(f0, 0) / sample_rate
    # All harmonics at once, as a (harmonics, samples) matrix: one big op is
    # much faster than a Python loop of small ones.
    k = torch.arange(1, 30, dtype=torch.float64).unsqueeze(1)
    freq = k * f0
    # Formant-like weighting: peaks near 700 Hz and 1800 Hz.
    weight = torch.exp(-(((freq - 700) / 250) ** 2)) + 0.6 * torch.exp(
        -(((freq - 1800) / 300) ** 2)
    )
    tone = ((weight + 0.02) * torch.sin(k * phase) * (freq < sample_rate / 2)).sum(0)
    envelope = torch.zeros(n, dtype=torch.float64)
    for start, stop in ((0.15, 0.45), (0.55, 0.8), (1.05, 1.35)):
        a, b = int(start * sample_rate), int(stop * sample_rate)
        # A shorter clip simply cuts off the later syllables.
        window = torch.hann_window(b - a, periodic=False, dtype=torch.float64)
        envelope[a:b] = window[: max(0, min(b, n) - a)]
    burst = torch.zeros(n, dtype=torch.float64)
    a, b = min(int(0.85 * sample_rate), n), min(int(0.98 * sample_rate), n)
    burst[a:b] = 0.05 * torch.randn(b - a, generator=g, dtype=torch.float64)
    burst = burst - burst.roll(1)  # a crude high-pass: fricatives are mostly high frequencies
    wave = tone * envelope / tone.abs().max() * 0.8 + burst
    # Peak at 0.9: several torchaudio filters clamp their output to [-1, 1].
    wave = 0.9 * wave / wave.abs().max()
    return wave.float().unsqueeze(0)


def descriptors() -> dict[str, Any]:
    """Per-frame measurements on the voice signal.

    detect_pitch_frequency uses normalised cross-correlation (autocorrelation)
    and a median filter; it reports a value for every frame, including
    silent ones, so read it where the syllables are; even there it sometimes
    reports half the true pitch (an octave error, the classic failure of
    autocorrelation trackers). The spectral centroid is
    the "centre of mass" of the spectrum: it jumps up in the noise burst.
    compute_deltas estimates the time derivative of each feature row;
    sliding_window_cmn subtracts a running mean per coefficient.
    """
    wave = voice()
    pitch = F.detect_pitch_frequency(
        wave, RATE, frame_time=0.02, win_length=5, freq_low=80, freq_high=400
    )
    n_fft, hop = 512, 160
    window = torch.hann_window(n_fft)
    centroid = F.spectral_centroid(wave, RATE, 0, window, n_fft, hop, n_fft)
    centroid_t = T.SpectralCentroid(RATE, n_fft=n_fft, hop_length=hop)(wave)
    mfcc = T.MFCC(
        sample_rate=RATE, n_mfcc=13, melkwargs={"n_fft": n_fft, "hop_length": hop, "n_mels": 40}
    )(wave)
    deltas = F.compute_deltas(mfcc, win_length=5)
    delta_deltas = T.ComputeDeltas(win_length=5)(deltas)
    # CMN works on (..., time, feature): transpose the MFCC (feature, time) first.
    cmn = F.sliding_window_cmn(mfcc.transpose(-1, -2), cmn_window=100, center=True)
    cmn_t = T.SlidingWindowCmn(cmn_window=100, center=True)(mfcc.transpose(-1, -2))
    pitch_t = torch.arange(pitch.shape[-1]) * (wave.shape[-1] / RATE) / pitch.shape[-1]
    true_f0 = 120 + 100 * pitch_t / 1.5
    voiced = ((pitch_t > 0.2) & (pitch_t < 0.4)) | ((pitch_t > 1.1) & (pitch_t < 1.3))
    return {
        "pitch time": pitch_t,
        "pitch": pitch[0],
        "true f0": true_f0,
        "centroid": centroid[0],
        "images": {
            "MFCC": mfcc[0],
            "delta (compute_deltas)": deltas[0],
            "delta-delta (ComputeDeltas)": delta_deltas[0],
            "after sliding_window_cmn": cmn[0].T,
        },
        "facts": {
            "pitch frames": pitch.shape[-1],
            "median |pitch - true f0| in voiced frames (Hz)": round(
                float((pitch[0][voiced] - true_f0[voiced]).abs().median()), 1
            ),
            "SpectralCentroid == spectral_centroid": bool(
                torch.allclose(centroid, centroid_t, equal_nan=True)
            ),
            "SlidingWindowCmn == sliding_window_cmn": bool(torch.allclose(cmn, cmn_t)),
            "mean per coefficient before CMN (first 3)": [
                round(float(v), 1) for v in mfcc[0, :3].mean(-1)
            ],
            "mean per coefficient after CMN (first 3)": [
                round(float(v), 2) for v in cmn[0, :, :3].mean(0)
            ],
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(descriptors())
