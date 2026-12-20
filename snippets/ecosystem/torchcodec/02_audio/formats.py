"""Every format: size, delay and round-trip error

From torch-tour torchcodec/02, Audio decoding and encoding. Runs on its own; needs torch, torchcodec.

Generated from src/torch_tour/ecosystem/torchcodec/t02_audio.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torchcodec.decoders as dec
import torchcodec.encoders as enc

# Container formats to try, with the codec FFmpeg picks for each. "adts" is
# raw AAC; "mp4" wraps the same AAC in an MP4 container.
FORMATS = ("wav", "flac", "wv", "aiff", "mp3", "ogg", "opus", "adts", "mp4")


def test_signal(seconds: float = 2.0, sample_rate: int = 16000) -> torch.Tensor:
    """A stereo float32 signal in [-1, 1]: a rising chirp left, a C major chord right.

    A chirp sweeps every frequency, so a spectrogram shows exactly which band
    a codec or a resampler removed; the chord is a steady musical sound.
    """
    t = torch.arange(int(seconds * sample_rate), dtype=torch.float64) / sample_rate
    top = min(3800.0, 0.45 * sample_rate)
    # Instantaneous frequency 200 + (top - 200) * t / seconds: a linear sweep.
    chirp = torch.sin(2 * math.pi * (200 * t + (top - 200) / (2 * seconds) * t**2))
    chord = sum(torch.sin(2 * math.pi * f * t) for f in (261.6, 329.6, 392.0)) / 3
    return (0.7 * torch.stack([chirp, chord])).float()


def align(reference: torch.Tensor, decoded: torch.Tensor, max_lag: int = 4000) -> dict[str, float]:
    """Find the delay of `decoded` against `reference` and the SNR once lined up.

    Lossy codecs may add silence at the start (encoder delay). Comparing
    sample by sample without lining up first would measure that shift, not
    the coding error. Cross-correlation through the FFT finds the shift.
    """
    a, b = reference.mean(0).double(), decoded.mean(0).double()
    n = a.numel() + b.numel()
    corr = torch.fft.irfft(torch.fft.rfft(b, n) * torch.fft.rfft(a, n).conj(), n)
    lags = torch.cat([torch.arange(max_lag + 1), torch.arange(-max_lag, 0)])
    lag = int(lags[torch.cat([corr[: max_lag + 1], corr[-max_lag:]]).argmax()])
    ref, out = (reference, decoded[:, lag:]) if lag >= 0 else (reference[:, -lag:], decoded)
    m = min(ref.shape[1], out.shape[1])
    ref, out = ref[:, :m].double(), out[:, :m].double()
    noise = (ref - out).pow(2).sum()
    snr = math.inf if noise == 0 else float(10 * torch.log10(ref.pow(2).sum() / noise))
    return {"lag (samples)": lag, "SNR (dB)": snr, "max abs error": float((ref - out).abs().max())}


def formats(seconds: float = 2.0, sample_rate: int = 16000) -> dict[str, Any]:
    """Encode the same signal in each format, decode it, and compare with the input.

    Decoding with `sample_rate=` set brings every format back to the input
    rate: Opus only works at 48 kHz internally, so without it the Opus file
    would decode to three times as many samples. "Lossless" formats still
    store integers by default: WAV and AIFF quantize the float input to 16
    bits (error up to 2**-16), FLAC to 24; WavPack keeps the floats as they are.
    """
    signal = test_signal(seconds, sample_rate)
    encoder = enc.AudioEncoder(signal, sample_rate=sample_rate)
    rows, encoded = [], {}
    for fmt in FORMATS:
        try:
            data = encoder.to_tensor(fmt)
        except RuntimeError as err:
            # FFmpeg builds differ; a missing encoder is a row, not a crash.
            rows.append({"format": fmt, "error": str(err).strip().splitlines()[-1][-120:]})
            continue
        decoder = dec.AudioDecoder(data, sample_rate=sample_rate)
        meta = decoder.metadata
        samples = decoder.get_all_samples()
        match = align(signal, samples.data)
        encoded[fmt] = data
        rows.append(
            {
                "format": fmt,
                "codec": meta.codec,
                "bytes": data.numel(),
                "ratio to raw float32": round(signal.numel() * 4 / data.numel(), 1),
                "stored sample_format": meta.sample_format,
                "stream sample_rate": meta.sample_rate,
                "bit_rate": meta.bit_rate,
                "decoded samples": samples.data.shape[1],
                "first pts (s)": round(samples.pts_seconds, 4),
                **match,
                "bit-exact": match["max abs error"] == 0.0,
            }
        )
    return {"rows": rows, "encoded": encoded, "signal": signal, "sample_rate": sample_rate}


if __name__ == "__main__":
    from pprint import pprint

    pprint(formats())
