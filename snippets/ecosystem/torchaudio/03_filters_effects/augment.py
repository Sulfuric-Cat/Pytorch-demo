"""SpecAugment masks, Fade and Vol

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


def music(seconds: float = 2.0, seed: int = 0) -> torch.Tensor:
    """A test signal with something for every effect, shape (1, samples), peak 0.8.

    Plucked notes of an arpeggio (sharp attacks show reverb tails and
    flanging), with harmonics up to a few kHz (filters have something to
    remove) and a little noise.
    """
    g = torch.Generator().manual_seed(seed)
    n = int(seconds * RATE)
    t = torch.arange(n, dtype=torch.float64) / RATE
    wave = torch.zeros(n, dtype=torch.float64)
    notes = (220.0, 277.2, 329.6, 440.0, 329.6, 277.2, 220.0, 164.8)
    step = n // len(notes)
    k = torch.arange(1, 9, dtype=torch.float64).unsqueeze(1)
    for i, f in enumerate(notes):
        local = t[: n - i * step]
        # Harmonics fall off as 1/k; each note decays exponentially (a pluck).
        note = (torch.sin(2 * math.pi * f * k * local) / k).sum(0) * torch.exp(-local * 4)
        wave[i * step :] += note
    wave += 0.01 * torch.randn(n, generator=g, dtype=torch.float64)
    return (0.8 * wave / wave.abs().max()).float().unsqueeze(0)


def augment(
    time_mask: int = 20,
    freq_mask: int = 12,
    iid: bool = False,
    fade_shape: str = "linear",
    seed: int = 0,
) -> dict[str, Any]:
    """Masks hide random bands of a spectrogram so a model cannot rely on any one.

    TimeMasking and FrequencyMasking draw the band width uniformly up to
    their parameter. On a batch, iid_masks=True draws a different mask per
    example; mask_along_axis_iid does the same in functional form. The masks
    draw from torch's global generator, so they run inside fork_rng. Fade
    ramps the ends with one of five shapes; Vol scales and clips to [-1, 1].
    """
    wave = music(1.0)
    mel = T.MelSpectrogram(RATE, n_fft=512, hop_length=128, n_mels=64)(wave)
    log_mel = torch.log(mel + 1e-6)
    batch = log_mel.repeat(3, 1, 1).unsqueeze(1)  # (batch, channel, mels, time)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        masked_t = T.TimeMasking(time_mask, iid_masks=iid)(batch, mask_value=float(log_mel.min()))
        masked = T.FrequencyMasking(freq_mask, iid_masks=iid)(
            masked_t, mask_value=float(log_mel.min())
        )
        functional = F.mask_along_axis(log_mel, mask_param=freq_mask, mask_value=0.0, axis=1)
        functional_iid = F.mask_along_axis_iid(batch, mask_param=time_mask, mask_value=0.0, axis=3)
    ramp = torch.ones(1, 8000)
    fades = {
        shape: T.Fade(fade_in_len=3000, fade_out_len=3000, fade_shape=shape)(ramp)[0]
        for shape in ("linear", "logarithmic", "exponential", "quarter_sine", "half_sine")
    }
    tone = 0.5 * torch.ones(1, 10)
    return {
        "masked": {f"example {i}": masked[i, 0] for i in range(3)},
        "fades": fades,
        "fade_shape": fade_shape,
        "faded": T.Fade(4000, 4000, fade_shape)(wave)[0],
        "facts": {
            "masked examples identical (iid_masks=False)": bool(
                torch.equal(masked[0], masked[1]) and torch.equal(masked[1], masked[2])
            ),
            "mask_along_axis: masked mel rows": int((functional[0] == 0).all(dim=-1).sum()),
            "mask_along_axis_iid: masked frames per example": [
                int((functional_iid[i, 0] == 0).all(dim=0).sum()) for i in range(3)
            ],
            "Vol(0.5, 'amplitude') on 0.5": float(T.Vol(0.5, "amplitude")(tone).max()),
            "Vol(-6, 'db') on 0.5": round(float(T.Vol(-6.0, "db")(tone).max()), 4),
            "Vol(0.25, 'power') on 0.5": float(T.Vol(0.25, "power")(tone).max()),
            "Vol(4.0) on 0.5 (clipped)": float(T.Vol(4.0)(tone).max()),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(augment())
