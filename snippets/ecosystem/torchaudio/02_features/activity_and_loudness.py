"""Voice activity and loudness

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


def activity_and_loudness(gain_db: float = -6.0, lead_seconds: float = 0.5) -> dict[str, Any]:
    """vad trims silence (and low noise) from the start of a recording;
    loudness measures perceived level in LUFS (ITU-R BS.1770).

    vad only trims the front. To trim both ends, the documented trick is to
    reverse, trim, and reverse again. Loudness follows the gain exactly
    (-6 dB gain gives about -6 LU) as long as the signal stays within [-1, 1]:
    the K-weighting filters inside clamp their output there. Unlike a plain
    RMS, loudness weights frequencies by how loud they sound and gates out
    silence.
    """
    g = torch.Generator().manual_seed(0)
    speech = voice()[:, int(0.1 * RATE) :]
    # Faint noise rather than digital zeros, as in a real recording.
    lead = 0.002 * torch.randn(1, int(lead_seconds * RATE), generator=g)
    padded = torch.cat([lead, speech, lead], dim=-1)
    front = F.vad(padded, RATE)
    # Reverse, trim the (new) front, reverse back: trims the end too.
    both = F.vad(T.Vad(RATE)(padded).flip(-1), RATE).flip(-1)
    level = float(F.loudness(padded, RATE))
    quieter = float(T.Loudness(RATE)(F.gain(padded, gain_db)))
    return {
        "waves": {
            "input": padded[0],
            "vad (front trimmed)": front[0],
            "trimmed at both ends": both[0],
        },
        "facts": {
            "input seconds": round(padded.shape[-1] / RATE, 3),
            "after vad (s)": round(front.shape[-1] / RATE, 3),
            "after reverse-vad-reverse (s)": round(both.shape[-1] / RATE, 3),
            "loudness (LUFS)": round(level, 2),
            f"loudness after {gain_db} dB gain": round(quieter, 2),
            "difference (LU)": round(quieter - level, 2),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(activity_and_loudness())
