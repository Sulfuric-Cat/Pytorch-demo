"""lfilter and filtfilt: phase, order and clamping

From torch-tour torchaudio/03, Filters, effects and augmentation. Runs on its own; needs torch, torchaudio.

Generated from src/torch_tour/ecosystem/torchaudio/t03_filters_effects.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torchaudio.functional as F

RATE = 16000


def lfilter_vs_filtfilt(cutoff: float = 300.0) -> dict[str, Any]:
    """lfilter is causal: it delays what it keeps. filtfilt runs the filter
    forwards and backwards, so the delays cancel (zero phase) and the
    attenuation doubles in dB. Both take the coefficients a (denominator)
    and b (numerator); `clamp=True` (the default) clips the output to [-1, 1].
    """
    t = torch.arange(RATE) / RATE
    slow = torch.sin(2 * math.pi * 50 * t)
    fast = 0.5 * torch.sin(2 * math.pi * 2000 * t)
    wave = (0.6 * (slow + fast)).unsqueeze(0)
    w0 = 2 * math.pi * cutoff / RATE
    alpha = math.sin(w0) / (2 * 0.707)
    b = torch.tensor([(1 - math.cos(w0)) / 2, 1 - math.cos(w0), (1 - math.cos(w0)) / 2])
    a = torch.tensor([1 + alpha, -2 * math.cos(w0), 1 - alpha])
    causal = F.lfilter(wave, a, b)
    zero_phase = F.filtfilt(wave, a, b)
    target = 0.6 * slow

    def lag(x: torch.Tensor) -> int:
        # Delay (in samples) that best lines the output up with the clean 50 Hz part.
        # Search within half a period of 50 Hz (160 samples) to stay unambiguous.
        n = 2 * RATE
        corr = torch.fft.irfft(torch.fft.rfft(x[0], n) * torch.fft.rfft(target, n).conj(), n)
        lags = torch.arange(-150, 151)
        return int(lags[corr[lags % n].argmax()])

    loud = 3 * wave
    # batching=True filters every row with its own coefficient set.
    batch = F.lfilter(
        wave.repeat(2, 1), torch.stack([a, a]), torch.stack([b, b * 0.5]), batching=True
    )
    return {
        "waves": {
            "input": wave[0, :800],
            "lfilter": causal[0, :800],
            "filtfilt": zero_phase[0, :800],
        },
        "facts": {
            "lfilter delay (samples)": lag(causal),
            "filtfilt delay (samples)": lag(zero_phase),
            "lfilter max on 3x input (clamp=True)": float(F.lfilter(loud, a, b).abs().max()),
            "lfilter max on 3x input (clamp=False)": round(
                float(F.lfilter(loud, a, b, clamp=False).abs().max()), 3
            ),
            "batched rows have their own coefficients": bool(
                torch.allclose(batch[1], 0.5 * batch[0], atol=1e-5)
            ),
            "2 kHz left after lfilter (RMS)": round(float(_band_rms(causal, 2000)), 4),
            "2 kHz left after filtfilt (RMS)": round(float(_band_rms(zero_phase, 2000)), 4),
        },
    }


def _band_rms(wave: torch.Tensor, frequency: float) -> float:
    """Amplitude of one frequency (1 s at 16 kHz, so bin index == Hz)."""
    spectrum = torch.fft.rfft(wave[0]).abs() / (wave.shape[-1] / 2)
    return float(spectrum[int(frequency)]) / math.sqrt(2)


if __name__ == "__main__":
    from pprint import pprint

    pprint(lfilter_vs_filtfilt())
