"""Short-time Fourier transform: a spectrogram and back

From torch-tour core/06, FFT, signal windows and special functions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t06_spectral_special.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch

FFT = torch.fft


def spectrogram(
    n_fft: int = 128, hop_length: int = 32, sample_rate: int = 1000, seconds: float = 2.0
) -> dict[str, Any]:
    """`torch.stft` of a rising chirp plus a steady tone, and `torch.istft` to invert it.

    One FFT says which frequencies a signal has but not when. The STFT slides a
    window along the signal and transforms each piece. `n_fft` trades the two
    resolutions against each other: longer windows separate close frequencies
    and blur events in time.
    """
    n = int(sample_rate * seconds)
    t = torch.arange(n, dtype=torch.float32) / sample_rate
    # A chirp sweeping 50 -> 400 Hz (the phase is the integral of the frequency)...
    chirp = torch.sin(2 * torch.pi * (50 * t + (350 / (2 * seconds)) * t**2))
    # ...a constant 120 Hz tone, and a click in the middle.
    signal = chirp + 0.5 * torch.sin(2 * torch.pi * 120 * t)
    signal[n // 2] += 4.0

    # periodic=True (the default) is the right window for spectral analysis:
    # shifted copies of it add up to a constant, which istft relies on.
    window = torch.hann_window(n_fft)
    # return_complex=True is required for real input: the old real-pair
    # output is gone.
    stft = torch.stft(
        signal, n_fft=n_fft, hop_length=hop_length, window=window, return_complex=True
    )
    try:
        restored = torch.istft(stft, n_fft=n_fft, hop_length=hop_length, window=window)
        # The frames cover hop_length * (frames - 1) samples, which can be a
        # little less than the signal; compare the part that came back.
        round_trip: float | str = float((restored - signal[: restored.numel()]).abs().max())
    except RuntimeError:
        # Inversion divides by the summed (squared) windows. With no overlap a
        # Hann window leaves samples of weight zero between frames, and istft
        # refuses rather than divide by zero.
        round_trip = "istft refused: the windows do not overlap enough to cover every sample"

    magnitude_db = 20 * torch.log10(stft.abs() + 1e-6)
    frames = stft.shape[1]
    quarter = frames // 4
    loudest = stft.abs()[:, quarter].argmax()
    return {
        "signal": signal,
        "time": t,
        "decibels": magnitude_db,
        "frame times": torch.arange(frames) * hop_length / sample_rate,
        "bin frequencies": FFT.rfftfreq(n_fft, d=1 / sample_rate),
        # (n_fft // 2 + 1) frequencies by (1 + n // hop) frames with center=True.
        "stft shape (frequencies, frames)": tuple(stft.shape),
        "stft dtype": str(stft.dtype),
        "frequency resolution (Hz)": sample_rate / n_fft,
        "time step between frames (ms)": 1000 * hop_length / sample_rate,
        "loudest frequency a quarter of the way in (Hz)": float(loudest) * sample_rate / n_fft,
        "chirp frequency at that moment (Hz)": 50 + 350 * (quarter * hop_length / n),
        "istft(stft(x)) max error": round_trip,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(spectrogram())
