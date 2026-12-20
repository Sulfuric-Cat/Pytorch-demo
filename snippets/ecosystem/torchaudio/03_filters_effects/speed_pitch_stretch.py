"""Speed, pitch and time stretch

From torch-tour torchaudio/03, Filters, effects and augmentation. Runs on its own; needs torch, torchaudio.

Generated from src/torch_tour/ecosystem/torchaudio/t03_filters_effects.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torchaudio.functional as F
import torchaudio.transforms as T

RATE = 16000


def speed_pitch_stretch(factor: float = 1.25, n_steps: int = 12, seed: int = 0) -> dict[str, Any]:
    """Three changes that sound alike but are not.

    speed resamples: shorter and higher, like a tape played fast. pitch_shift
    changes pitch and keeps the length (time stretch plus resampling).
    TimeStretch changes the length and keeps the pitch, by a phase vocoder on
    the complex spectrogram. SpeedPerturbation picks one factor at random per
    call, which is how speech recipes augment data; it uses torch's global
    generator, so it runs inside fork_rng.

    Cost trap: pitch_shift resamples from int(rate / 2 ** (n_steps / 12)) Hz
    to rate. For an octave (12 steps) that is 8000 to 16000, a cheap 1:2
    ratio; for one semitone it is 15101 to 16000, which share no common
    factor, and the sinc kernel becomes enormous (seconds per call here).
    """
    t = torch.arange(RATE) / RATE
    tone = (0.5 * torch.sin(2 * math.pi * 440 * t)).unsqueeze(0)
    faster, _ = F.speed(tone, RATE, factor)
    faster_t, _ = T.Speed(RATE, factor)(tone)
    shifted = F.pitch_shift(tone, RATE, n_steps)
    shifter = T.PitchShift(RATE, n_steps)
    # PitchShift is a lazy module: its resampling kernel is built on the first call.
    shifter.initialize_parameters(tone)
    shifted_t = shifter(tone)
    n_fft, hop = 512, 128
    spec = torch.stft(tone[0], n_fft, hop, window=torch.hann_window(n_fft), return_complex=True)
    stretched_spec = T.TimeStretch(hop_length=hop, n_freq=n_fft // 2 + 1, fixed_rate=factor)(spec)
    advance = torch.linspace(0, math.pi * hop, n_fft // 2 + 1).unsqueeze(1)
    by_vocoder = F.phase_vocoder(spec, factor, advance)
    stretched = torch.istft(stretched_spec, n_fft, hop, window=torch.hann_window(n_fft))
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        perturb = T.SpeedPerturbation(RATE, [0.9, 1.0, 1.1])
        lengths = [perturb(tone)[0].shape[-1] for _ in range(6)]

    def pitch(x: torch.Tensor) -> float:
        # Strongest frequency, refined by the spectrum's sampling resolution.
        n = x.shape[-1]
        return float(torch.fft.rfftfreq(n, 1 / RATE)[torch.fft.rfft(x.reshape(-1)).abs().argmax()])

    rows = [
        {"method": "input", "seconds": tone.shape[-1] / RATE, "pitch (Hz)": pitch(tone)},
        {
            "method": f"speed x{factor}",
            "seconds": faster.shape[-1] / RATE,
            "pitch (Hz)": pitch(faster),
        },
        {
            "method": f"pitch_shift {n_steps:+d} semitones",
            "seconds": shifted.shape[-1] / RATE,
            "pitch (Hz)": pitch(shifted),
        },
        {
            "method": f"TimeStretch rate {factor}",
            "seconds": stretched.shape[-1] / RATE,
            "pitch (Hz)": pitch(stretched),
        },
    ]
    return {
        "rows": rows,
        "waves": {"speed": faster[0], "pitch_shift": shifted[0], "TimeStretch": stretched},
        "facts": {
            "expected pitch after shift (Hz)": round(440 * 2 ** (n_steps / 12), 1),
            "T.Speed == F.speed": bool(torch.allclose(faster, faster_t)),
            "T.PitchShift == F.pitch_shift": bool(torch.allclose(shifted, shifted_t, atol=1e-5)),
            "phase_vocoder == TimeStretch": bool(
                torch.allclose(by_vocoder, stretched_spec, atol=1e-4)
            ),
            "spectrogram frames before / after stretch": (
                f"{spec.shape[-1]} / {stretched_spec.shape[-1]}"
            ),
            "SpeedPerturbation lengths over 6 calls": lengths,
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(speed_pitch_stretch())
