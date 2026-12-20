"""Kaldi-compatible features against torchaudio's own

From torch-tour torchaudio/02, Spectral features. Runs on its own; needs torch, torchaudio.

Generated from src/torch_tour/ecosystem/torchaudio/t02_features.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torchaudio.compliance.kaldi as kaldi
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


def kaldi_compat(num_mel_bins: int = 40) -> dict[str, Any]:
    """compliance.kaldi reproduces Kaldi's compute-fbank-feats and friends.

    Kaldi's defaults differ from torchaudio's: 25 ms frames every 10 ms with
    snip_edges (no padding, so fewer frames), a "povey" window, DC removal,
    pre-emphasis 0.97, log of a floored energy, and (time, feature) output
    instead of (feature, time). The two log-mel features still carry the same
    information, which the correlation shows.
    """
    wave = voice()
    # Kaldi works on int16-scale samples; the scale only shifts log features.
    scaled = wave * 32768
    fbank = kaldi.fbank(scaled, num_mel_bins=num_mel_bins, sample_frequency=RATE)
    mfcc = kaldi.mfcc(scaled, num_mel_bins=num_mel_bins, sample_frequency=RATE)
    spec = kaldi.spectrogram(scaled, sample_frequency=RATE)
    mel = T.MelSpectrogram(
        sample_rate=RATE,
        n_fft=512,
        win_length=400,
        hop_length=160,
        n_mels=num_mel_bins,
        f_min=20.0,
        center=False,
    )(scaled)
    log_mel = torch.log(mel.clamp_min(1e-6))[0].T  # (time, mels) like Kaldi
    frames = min(log_mel.shape[0], fbank.shape[0])
    a = fbank[:frames].flatten() - fbank[:frames].mean()
    b = log_mel[:frames].flatten() - log_mel[:frames].mean()
    corr = float((a * b).sum() / (a.norm() * b.norm()))
    return {
        "images": {"kaldi.fbank (log mel)": fbank.T, "log MelSpectrogram (torchaudio)": log_mel.T},
        "facts": {
            "kaldi.fbank shape (frames, mels)": tuple(fbank.shape),
            "kaldi.mfcc shape (frames, ceps)": tuple(mfcc.shape),
            "kaldi.spectrogram shape (frames, bins)": tuple(spec.shape),
            "MelSpectrogram shape (mels, frames)": tuple(mel.shape[-2:]),
            "frames by Kaldi's formula 1 + (N - 400) // 160": 1 + (wave.shape[-1] - 400) // 160,
            "correlation of the two log-mel features": round(corr, 3),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(kaldi_compat())
