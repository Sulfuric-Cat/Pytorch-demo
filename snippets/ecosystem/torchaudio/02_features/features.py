"""Spectrogram, mel spectrogram, MFCC and LFCC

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


def features(
    n_fft: int = 512, hop_length: int = 160, n_mels: int = 64, n_mfcc: int = 20
) -> dict[str, Any]:
    """Four views of the same signal, from detailed to compact.

    The spectrogram has n_fft / 2 + 1 linear frequency bins. The mel
    spectrogram pools them with triangular filters spaced like human pitch
    perception (narrow at low frequencies, wide at high ones). MFCC takes
    the log and a DCT across the mel bands: a few coefficients describe the
    spectral envelope (the "vowel") and drop the harmonic fine structure
    (the "pitch"). LFCC is the same with linearly spaced filters.
    """
    wave = voice()
    to_db = T.AmplitudeToDB(stype="power", top_db=80)
    spec = T.Spectrogram(n_fft=n_fft, hop_length=hop_length)(wave)
    mel = T.MelSpectrogram(sample_rate=RATE, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)(
        wave
    )
    mfcc = T.MFCC(
        sample_rate=RATE,
        n_mfcc=n_mfcc,
        melkwargs={"n_fft": n_fft, "hop_length": hop_length, "n_mels": n_mels},
    )(wave)
    lfcc = T.LFCC(
        sample_rate=RATE,
        n_lfcc=n_mfcc,
        n_filter=n_mels,
        speckwargs={"n_fft": n_fft, "hop_length": hop_length},
    )(wave)
    # MelSpectrogram is exactly Spectrogram followed by MelScale.
    two_step = T.MelScale(n_mels=n_mels, sample_rate=RATE, n_stft=n_fft // 2 + 1)(spec)
    window = torch.hann_window(n_fft)
    functional = F.spectrogram(
        wave,
        pad=0,
        window=window,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        power=2.0,
        normalized=False,
    )
    return {
        "wave": wave[0],
        "images": {
            f"Spectrogram (dB), {spec.shape[-2]} bins": to_db(spec)[0],
            f"MelSpectrogram (dB), {n_mels} mels": to_db(mel)[0],
            f"MFCC, {n_mfcc} coefficients": mfcc[0],
            f"LFCC, {n_mfcc} coefficients": lfcc[0],
        },
        "shapes": {
            "waveform": tuple(wave.shape),
            "Spectrogram": tuple(spec.shape),
            "MelSpectrogram": tuple(mel.shape),
            "MFCC": tuple(mfcc.shape),
            "LFCC": tuple(lfcc.shape),
            "frames = 1 + samples // hop_length (center=True)": 1 + wave.shape[-1] // hop_length,
            "MelSpectrogram == MelScale(Spectrogram)": bool(
                torch.allclose(mel, two_step, rtol=1e-4, atol=1e-6)
            ),
            "functional.spectrogram == transforms.Spectrogram": bool(
                torch.allclose(functional, spec)
            ),
        },
        "seconds": wave.shape[-1] / RATE,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(features())
