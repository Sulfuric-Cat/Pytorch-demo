"""Back to sound: inverse STFT, Griffin-Lim, inverse mel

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


def inversion(n_iter: int = 16, momentum: float = 0.99, seed: int = 0) -> dict[str, Any]:
    """Three ways back to a waveform, from most to least information.

    The complex STFT keeps the phase, so InverseSpectrogram is exact. A power
    spectrogram has lost the phase; Griffin-Lim estimates one by iterating
    STFT and inverse STFT (momentum speeds it up). A mel spectrogram has also
    lost frequency detail; InverseMelScale solves a least-squares problem to
    get a linear spectrogram back first. GriffinLim starts from random phase
    drawn from torch's global generator, so it runs inside fork_rng.
    """
    wave = voice()
    n_fft, hop = 512, 128
    complex_spec = T.Spectrogram(n_fft=n_fft, hop_length=hop, power=None)(wave)
    exact = T.InverseSpectrogram(n_fft=n_fft, hop_length=hop)(complex_spec, length=wave.shape[-1])
    window = torch.hann_window(n_fft)
    exact_f = F.inverse_spectrogram(
        complex_spec, wave.shape[-1], 0, window, n_fft, hop, n_fft, normalized=False
    )
    power = complex_spec.abs() ** 2
    mel = T.MelScale(n_mels=80, sample_rate=RATE, n_stft=n_fft // 2 + 1)(power)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        griffin = T.GriffinLim(
            n_fft=n_fft, hop_length=hop, n_iter=n_iter, momentum=momentum, length=wave.shape[-1]
        )
        from_power = griffin(power)
        # At this n_fft the lowest mel filters are narrower than an STFT bin and
        # overlap on the same few bins, so the filter matrix is rank deficient:
        # "gelsd" (SVD based) copes with that, the default "gels" fails.
        linear_again = T.InverseMelScale(
            n_stft=n_fft // 2 + 1, n_mels=80, sample_rate=RATE, driver="gelsd"
        )(mel)
        from_mel = griffin(linear_again)
        functional_gl = F.griffinlim(
            power, window, n_fft, hop, n_fft, 2.0, n_iter, momentum, wave.shape[-1], rand_init=False
        )

    def convergence(estimate: torch.Tensor) -> float:
        # Spectral convergence: how far the magnitude of the result is from the target, in dB.
        mag = T.Spectrogram(n_fft=n_fft, hop_length=hop, power=1.0)(estimate)
        target = complex_spec.abs()
        return round(float(20 * torch.log10((mag - target).norm() / target.norm())), 1)

    return {
        "waves": {
            "original": wave[0],
            "InverseSpectrogram (has phase)": exact[0],
            f"GriffinLim, {n_iter} iterations": from_power[0],
            "InverseMelScale + GriffinLim": from_mel[0],
        },
        "facts": {
            "InverseSpectrogram max error": float((exact - wave).abs().max()),
            "functional.inverse_spectrogram equal": bool(torch.allclose(exact, exact_f, atol=1e-6)),
            "spectral convergence (dB), GriffinLim": convergence(from_power),
            "spectral convergence (dB), inverse mel + GriffinLim": convergence(from_mel),
            "spectral convergence (dB), functional griffinlim, zero initial phase": convergence(
                functional_gl
            ),
            "sample-wise error of GriffinLim (phase differs)": round(
                float((from_power - wave).abs().mean()), 3
            ),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(inversion())
