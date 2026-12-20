"""SQUIM: speech quality without a reference

From torch-tour torchaudio/06, Pipelines and datasets. Runs on its own; needs torch, torchaudio.

Generated from src/torch_tour/ecosystem/torchaudio/t06_pipelines_datasets.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torchaudio.functional as F
import torchaudio.pipelines as P


class Unavailable(RuntimeError):
    """A feature cannot run on this machine. `reason` says why, `fix` how to enable it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(reason if not fix else f"{reason} {fix}")
        self.reason = reason
        self.fix = fix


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


def _need_download(what: str, size: str) -> None:
    raise Unavailable(
        f"{what} needs its pretrained weights ({size}), which are not downloaded by default.",
        "Switch on 'download' to fetch them into the torch hub cache (TORCH_HOME).",
    )


def squim(download: bool = False, snr_db: float = 5.0, seed: int = 0) -> dict[str, Any]:
    """SQUIM_OBJECTIVE estimates STOI, PESQ and SI-SDR from the degraded signal alone.

    Those three metrics normally need the clean reference; the model learned
    to predict them without it. Here the reference is known, so the true
    SI-SDR can be put next to the estimate. The synthetic voice is not real
    speech, and it shows: the model rates even the clean signal as badly
    degraded. Its numbers are only meaningful on real speech.
    """
    if not download:
        _need_download("SQUIM_OBJECTIVE", "30 MB")
    bundle = P.SQUIM_OBJECTIVE
    model = bundle.get_model()
    clean = voice(seconds=1.5)
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(seed))
    # add_noise scales the noise to hit the SNR exactly, so the true SI-SDR is known.
    noisy = F.add_noise(clean, noise, torch.tensor([snr_db]))
    rows = []
    with torch.no_grad():
        for label, wave in (("clean", clean), (f"noise at {snr_db:g} dB SNR", noisy)):
            stoi, pesq, si_sdr = model(wave)
            rows.append(
                {
                    "input": label,
                    "STOI estimate (0-1)": round(float(stoi), 3),
                    "PESQ estimate (1-4.5)": round(float(pesq), 2),
                    "SI-SDR estimate (dB)": round(float(si_sdr), 1),
                    "true SI-SDR (dB)": round(_si_sdr(clean, wave), 1),
                }
            )
    return {
        "rows": rows,
        "sample_rate": bundle.sample_rate,
        "waves": {"clean": clean[0], "noisy": noisy[0]},
    }


def _si_sdr(reference: torch.Tensor, estimate: torch.Tensor) -> float:
    """Scale-invariant SDR: project the estimate on the reference, compare the residual."""
    scale = (estimate * reference).sum() / reference.pow(2).sum()
    target = scale * reference
    residual = estimate - target
    if residual.pow(2).sum() == 0:
        return math.inf
    return float(10 * torch.log10(target.pow(2).sum() / residual.pow(2).sum()))


if __name__ == "__main__":
    from pprint import pprint

    pprint(squim())
