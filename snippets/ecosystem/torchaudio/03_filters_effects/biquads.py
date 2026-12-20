"""The biquad family: frequency responses

From torch-tour torchaudio/03, Filters, effects and augmentation. Runs on its own; needs torch, torchaudio.

Generated from src/torch_tour/ecosystem/torchaudio/t03_filters_effects.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torchaudio.functional as F

RATE = 16000


def response_db(filter_fn, n: int = 8192, amplitude: float = 0.1) -> torch.Tensor:
    """|H(f)| in dB, measured by filtering an impulse and taking its FFT.

    The impulse is 0.1 high, not 1: torchaudio's filters clamp their output
    to [-1, 1] by default, which would cut the peaks of a boosting filter's
    impulse response and distort the measurement.
    """
    impulse = torch.zeros(1, n, dtype=torch.float64)
    impulse[0, 0] = amplitude
    out = filter_fn(impulse)[0] / amplitude
    return 20 * torch.log10(torch.fft.rfft(out).abs().clamp_min(1e-6))


def biquads(frequency: float = 1000.0, q: float = 0.707, gain_db: float = 6.0) -> dict[str, Any]:
    """Every *_biquad filter's magnitude response at one centre or cutoff frequency.

    A biquad is y[n] = (b0 x[n] + b1 x[n-1] + b2 x[n-2] - a1 y[n-1] - a2 y[n-2]) / a0;
    the named functions only compute the six coefficients (from the Audio EQ
    Cookbook) and call biquad. Q sets the sharpness, gain the boost or cut of
    shelving and peaking filters. allpass changes phase only, so its
    magnitude is flat. deemph and riaa are fixed curves (CD de-emphasis and
    the vinyl playback curve) defined for 44.1 kHz.
    """
    sr = RATE
    filters = {
        "lowpass_biquad": lambda x: F.lowpass_biquad(x, sr, frequency, q),
        "highpass_biquad": lambda x: F.highpass_biquad(x, sr, frequency, q),
        "bandpass_biquad": lambda x: F.bandpass_biquad(x, sr, frequency, q),
        "bandpass, const_skirt_gain": lambda x: F.bandpass_biquad(
            x, sr, frequency, q, const_skirt_gain=True
        ),
        "bandreject_biquad": lambda x: F.bandreject_biquad(x, sr, frequency, q),
        "band_biquad": lambda x: F.band_biquad(x, sr, frequency, q),
        "allpass_biquad": lambda x: F.allpass_biquad(x, sr, frequency, q),
        "equalizer_biquad": lambda x: F.equalizer_biquad(x, sr, frequency, gain_db, q),
        "bass_biquad (shelf below)": lambda x: F.bass_biquad(x, sr, gain_db, frequency, q),
        "treble_biquad (shelf above)": lambda x: F.treble_biquad(x, sr, gain_db, frequency, q),
    }
    n = 8192
    responses = {name: response_db(fn, n) for name, fn in filters.items()}
    # deemph and riaa only exist for fixed rates (44.1 kHz and up). Measuring
    # them at 44.1 kHz with a longer FFT gives the same 1.95 Hz bin spacing,
    # so their first 4097 bins line up with the 16 kHz axis (0 to 8 kHz).
    n_441 = round(n * 44100 / sr)
    responses["deemph_biquad (44.1 kHz)"] = response_db(lambda x: F.deemph_biquad(x, 44100), n_441)[
        : n // 2 + 1
    ]
    responses["riaa_biquad (44.1 kHz)"] = response_db(lambda x: F.riaa_biquad(x, 44100), n_441)[
        : n // 2 + 1
    ]
    # The same lowpass written out by hand from the cookbook formulas.
    w0 = 2 * math.pi * frequency / sr
    alpha = math.sin(w0) / (2 * q)
    b = ((1 - math.cos(w0)) / 2, 1 - math.cos(w0), (1 - math.cos(w0)) / 2)
    a = (1 + alpha, -2 * math.cos(w0), 1 - alpha)
    by_hand = response_db(lambda x: F.biquad(x, *b, *a), n)
    freqs = torch.fft.rfftfreq(n, 1 / sr)
    nearest = int((freqs - frequency).abs().argmin())
    return {
        "frequencies": freqs,
        "responses": responses,
        "facts": {
            "biquad(cookbook lowpass) == lowpass_biquad": bool(
                torch.allclose(by_hand, responses["lowpass_biquad"], atol=1e-4)
            ),
            f"lowpass gain at {frequency:g} Hz (dB)": round(
                float(responses["lowpass_biquad"][nearest]), 2
            ),
            f"equalizer gain at {frequency:g} Hz (dB)": round(
                float(responses["equalizer_biquad"][nearest]), 2
            ),
            "allpass: largest deviation from 0 dB": round(
                float(responses["allpass_biquad"].abs().max()), 4
            ),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(biquads())
