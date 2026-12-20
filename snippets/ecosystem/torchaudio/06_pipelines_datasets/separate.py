"""ConvTasNet: separate two synthetic talkers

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


def _si_sdr(reference: torch.Tensor, estimate: torch.Tensor) -> float:
    """Scale-invariant SDR: project the estimate on the reference, compare the residual."""
    scale = (estimate * reference).sum() / reference.pow(2).sum()
    target = scale * reference
    residual = estimate - target
    if residual.pow(2).sum() == 0:
        return math.inf
    return float(10 * torch.log10(target.pow(2).sum() / residual.pow(2).sum()))


def separate(download: bool = False, seed: int = 0) -> dict[str, Any]:
    """CONVTASNET_BASE_LIBRI2MIX splits an 8 kHz mixture of two speakers.

    The talkers here are synthetic voices at different pitches, which the
    model never saw in training, so the separation is imperfect. The
    outputs come in arbitrary order (permutation invariance), so each is
    matched to the source it resembles most.
    """
    if not download:
        _need_download("CONVTASNET_BASE_LIBRI2MIX", "20 MB")
    bundle = P.CONVTASNET_BASE_LIBRI2MIX
    rate = bundle.sample_rate
    model = bundle.get_model()
    low = F.resample(voice(seconds=1.5, seed=seed), 16000, rate)
    # A second "talker": the same voice played 1.5x faster is higher and different in time.
    high, _ = F.speed(voice(seconds=2.25, seed=seed + 1), 16000, 1.5)
    high = F.resample(high, 16000, rate)[:, : low.shape[-1]]
    mixture = low + high
    with torch.no_grad():
        estimates = model(mixture.unsqueeze(0))[0]
    sources = {"lower talker": low[0], "higher talker": high[0]}
    rows = []
    for name, source in sources.items():
        scores = [_si_sdr(source, est) for est in estimates]
        best = max(range(len(scores)), key=scores.__getitem__)
        rows.append(
            {
                "source": name,
                "SI-SDR of the mixture (dB)": round(_si_sdr(source, mixture[0]), 1),
                "SI-SDR of the best output (dB)": round(scores[best], 1),
                "best output index": best,
            }
        )
    return {
        "rows": rows,
        "sample_rate": rate,
        "waves": {"mixture": mixture[0], "output 0": estimates[0], "output 1": estimates[1]},
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(separate())
