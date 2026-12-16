"""torchaudio/01 · Waveforms, I/O bridge and resampling.

torchaudio is in a maintenance phase: no new features, and its own file I/O
is gone. torchaudio.load and torchaudio.save still exist, as thin wrappers over
torchcodec (load_with_torchcodec, save_with_torchcodec), so old code keeps
running. What torchaudio still contributes is signal processing on waveform
tensors: here band-limited resampling (and the aliasing it prevents),
mu-law companding, gain, dither, decibel conversions and pre-emphasis.

Docs: https://docs.pytorch.org/audio/stable/torchaudio.html
      https://docs.pytorch.org/audio/stable/functional.html
      https://docs.pytorch.org/audio/stable/transforms.html
      https://docs.pytorch.org/audio/stable/tutorials/audio_resampling_tutorial.html
"""

from __future__ import annotations

import math
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

import torch

from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

torchaudio = optional_import("torchaudio")
F = optional_import("torchaudio.functional")
T = optional_import("torchaudio.transforms")
codec_decoders = optional_import("torchcodec.decoders")

_M = "maintenance"
_DOCS = "https://docs.pytorch.org/audio/stable"

TOPIC = Topic(
    id="torchaudio/01",
    title="Waveforms, I/O bridge and resampling",
    summary=(
        "torchaudio.load and save as wrappers over torchcodec, then signal processing on "
        "waveform tensors: resample and Resample with their quality parameters and the "
        "aliasing they prevent, mu-law companding, gain, dither, amplitude/dB conversion and "
        "pre-/de-emphasis."
    ),
    requires=("lib:torchaudio",),
    apis=(
        Api("torchaudio.load", _M),
        Api("torchaudio.save", _M),
        Api("torchaudio.load_with_torchcodec", _M),
        Api("torchaudio.save_with_torchcodec", _M),
        Api("torchaudio.functional.resample", _M),
        Api("torchaudio.transforms.Resample", _M),
        Api("torchaudio.functional.mu_law_encoding", _M),
        Api("torchaudio.functional.mu_law_decoding", _M),
        Api("torchaudio.transforms.MuLawEncoding", _M),
        Api("torchaudio.transforms.MuLawDecoding", _M),
        Api("torchaudio.functional.gain", _M),
        Api("torchaudio.functional.dither", _M),
        Api("torchaudio.functional.amplitude_to_DB", _M),
        Api("torchaudio.functional.DB_to_amplitude", _M),
        Api("torchaudio.transforms.AmplitudeToDB", _M),
        Api("torchaudio.functional.preemphasis", _M),
        Api("torchaudio.functional.deemphasis", _M),
        Api("torchaudio.transforms.Preemphasis", _M),
        Api("torchaudio.transforms.Deemphasis", _M),
    ),
    docs=(
        f"{_DOCS}/tutorials/audio_resampling_tutorial.html",
        f"{_DOCS}/tutorials/audio_io_tutorial.html",
        "https://github.com/pytorch/audio/issues/3902",
    ),
)


def chirp(
    seconds: float = 1.0, sample_rate: int = 16000, f0: float = 50.0, f1: float | None = None
):
    """A linear sweep from f0 to f1 (default: just below Nyquist), shape (1, samples)."""
    f1 = f1 if f1 is not None else 0.48 * sample_rate
    t = torch.arange(int(seconds * sample_rate), dtype=torch.float64) / sample_rate
    phase = 2 * math.pi * (f0 * t + (f1 - f0) / (2 * seconds) * t**2)
    return (0.8 * torch.sin(phase)).float().unsqueeze(0)


def spectrogram_db(wave: torch.Tensor, n_fft: int = 256, hop: int = 64) -> torch.Tensor:
    """|STFT| in dB of the first channel, (bins, frames), floored at -100 dB for display."""
    window = torch.hann_window(n_fft, dtype=wave.dtype)
    spec = torch.stft(
        wave.reshape(-1, wave.shape[-1])[0], n_fft, hop, window=window, return_complex=True
    )
    return 20 * torch.log10(spec.abs().clamp_min(1e-5))


@demo("torchaudio.load and save: the torchcodec bridge", requires=("lib:torchcodec", "ffmpeg"))
def io_bridge(frame_offset: int = 8000, num_frames: int = 400) -> dict[str, Any]:
    """Save and load through torchaudio, and see that torchcodec does the work.

    The old parameters still parse, but those torchcodec cannot honour only
    raise a warning: `normalize=False` no longer returns integers, and
    `bits_per_sample` / `encoding` do not choose the stored sample format.
    New code should call torchcodec's AudioDecoder and AudioEncoder directly.
    """
    sample_rate = 16000
    t = torch.arange(sample_rate) / sample_rate
    stereo = 0.5 * torch.stack([torch.sin(2 * math.pi * 440 * t), torch.sin(2 * math.pi * 660 * t)])
    rows = []
    with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for ext in ("wav", "flac", "mp3", "ogg"):
            path = Path(folder) / f"tone.{ext}"
            # The file extension picks the format, as in AudioEncoder.to_file.
            torchaudio.save(path, stereo, sample_rate)
            loaded, rate = torchaudio.load(path)
            rows.append(
                {
                    "file": path.name,
                    "bytes": path.stat().st_size,
                    "loaded shape": tuple(loaded.shape),
                    "rate": rate,
                    "dtype": str(loaded.dtype),
                    "max abs error": round(
                        float((loaded[:, :sample_rate] - stereo).abs().max()), 5
                    ),
                }
            )
        wav = Path(folder) / "tone.wav"
        part, _ = torchaudio.load(wav, frame_offset=frame_offset, num_frames=num_frames)
        last, _ = torchaudio.load(wav, channels_first=False)
        torchaudio.save_with_torchcodec(Path(folder) / "direct.flac", stereo, sample_rate)
        direct, _ = torchaudio.load_with_torchcodec(Path(folder) / "direct.flac")
        same_as_torchcodec = torch.equal(
            torchaudio.load(wav)[0], codec_decoders.AudioDecoder(wav).get_all_samples().data
        )
        # Legacy arguments that are accepted but ignored, with a warning.
        torchaudio.load(wav, normalize=False)
        torchaudio.save(Path(folder) / "legacy.wav", stereo, sample_rate, bits_per_sample=8)
        legacy_format = codec_decoders.AudioDecoder(
            Path(folder) / "legacy.wav"
        ).metadata.sample_format
        with open(wav, "rb") as handle:
            from_handle, _ = torchaudio.load(handle)
    messages = sorted({str(w.message).split(".")[0] for w in caught})
    return {
        "rows": rows,
        "facts": {
            f"load(frame_offset={frame_offset}, num_frames={num_frames}) shape": tuple(part.shape),
            "load(channels_first=False) shape": tuple(last.shape),
            "load from an open file handle shape": tuple(from_handle.shape),
            "load_with_torchcodec round trip shape": tuple(direct.shape),
            "torchaudio.load equals torchcodec AudioDecoder": same_as_torchcodec,
            "save(bits_per_sample=8) actually stored": legacy_format,
        },
        "warnings": messages,
    }


@demo("Resampling and aliasing")
def resampling(
    new_rate: int = 6000,
    lowpass_filter_width: int = 6,
    rolloff: float = 0.99,
    method: str = "sinc_interp_hann",
) -> dict[str, Any]:
    """Downsample a 50 Hz to 7.7 kHz sweep from 16 kHz, properly and naively.

    A sampled signal cannot hold frequencies above half its rate (Nyquist).
    Keeping every k-th sample (or interpolating without a filter) folds
    those frequencies back as false tones: aliasing, visible as a second,
    descending sweep. resample() low-pass filters first. `rolloff` sets the
    cutoff as a fraction of the new Nyquist; `lowpass_filter_width` the
    filter length (sharper and slower when larger); `method` the window.
    """
    sample_rate = 16000
    sweep = chirp(1.0, sample_rate)
    proper = F.resample(sweep, sample_rate, new_rate, lowpass_filter_width, rolloff, method)
    # Naive: linear interpolation at the new sample times, no low-pass filter.
    positions = torch.arange(0, sweep.shape[-1] - 1, sample_rate / new_rate)
    low = positions.floor().long()
    frac = positions - low
    naive = (sweep[0, low] * (1 - frac) + sweep[0, low + 1] * frac).unsqueeze(0)
    # In the last 40 % of the sweep the input is above the new Nyquist, so an
    # ideal resampler outputs silence there; whatever remains is aliasing.
    tail = slice(int(0.6 * proper.shape[-1]), None)
    return {
        "input": spectrogram_db(sweep),
        "resample()": spectrogram_db(proper),
        "naive interpolation": spectrogram_db(naive),
        "new_rate": new_rate,
        "waves": {"resample()": proper[0], "naive interpolation": naive[0]},
        "facts": {
            "input samples": sweep.shape[-1],
            "output samples": proper.shape[-1],
            "new Nyquist (Hz)": new_rate / 2,
            "RMS where input > new Nyquist, resample()": round(
                float(proper[0, tail].pow(2).mean().sqrt()), 4
            ),
            "same region, naive": round(float(naive[0, tail].pow(2).mean().sqrt()), 4),
            "input RMS": round(float(sweep.pow(2).mean().sqrt()), 4),
        },
    }


@demo("Resample (transform) caches its kernel", fast={"repeats": 2})
def resample_transform(repeats: int = 5) -> dict[str, Any]:
    """transforms.Resample builds the filter once; functional.resample rebuilds it each call.

    Same numbers either way. In a data pipeline that resamples every clip
    from the same rate, keep one Resample module. The kaiser method takes
    a `beta` that trades stop-band attenuation for transition width.
    """
    wave = chirp(1.0, 48000)
    # The kernel depends only on the two rates, so the module computes it here, once.
    module = T.Resample(48000, 16000)
    start = time.perf_counter()
    for _ in range(repeats):
        functional = F.resample(wave, 48000, 16000)
    functional_ms = 1000 * (time.perf_counter() - start) / repeats
    start = time.perf_counter()
    for _ in range(repeats):
        transformed = module(wave)
    module_ms = 1000 * (time.perf_counter() - start) / repeats
    # beta=14.77 is the value librosa's "kaiser_best" uses.
    kaiser = F.resample(wave, 48000, 16000, resampling_method="sinc_interp_kaiser", beta=14.77)
    return {
        "functional.resample (ms per call)": round(functional_ms, 2),
        "transforms.Resample (ms per call)": round(module_ms, 2),
        "max difference between the two": float((functional - transformed).abs().max()),
        "kernel buffer shape": tuple(module.kernel.shape),
        "output shape": tuple(transformed.shape),
        "kaiser vs hann max difference": round(float((kaiser - functional).abs().max()), 4),
    }


@demo("Mu-law companding")
def mu_law(quantization_channels: int = 256) -> dict[str, Any]:
    """8-bit telephone-style quantization: mu-law against plain linear steps.

    Mu-law spends its levels logarithmically, many near zero and few near
    full scale, which suits audio whose quiet parts matter as much as the
    loud ones. With the same number of levels it keeps a quiet signal far
    cleaner than linear quantization does. WaveNet-style models predict
    these 256 classes instead of a continuous value.
    """
    t = torch.arange(16000) / 16000
    # A loud tone followed by a quiet one (-40 dB).
    wave = torch.cat(
        [
            0.9 * torch.sin(2 * math.pi * 220 * t[:8000]),
            0.009 * torch.sin(2 * math.pi * 220 * t[8000:]),
        ]
    )
    codes = F.mu_law_encoding(wave, quantization_channels)
    back = F.mu_law_decoding(codes, quantization_channels)
    # Linear quantization to the same number of levels over [-1, 1].
    step = 2 / (quantization_channels - 1)
    linear = ((wave + 1) / step).round() * step - 1
    quiet = slice(8000, None)

    def snr(ref: torch.Tensor, out: torch.Tensor) -> float:
        noise = (ref - out).pow(2).sum()
        return (
            math.inf if noise == 0 else round(float(10 * torch.log10(ref.pow(2).sum() / noise)), 2)
        )

    grid = torch.linspace(-1, 1, 401)
    return {
        "curve x": grid,
        "curve": F.mu_law_decoding(
            F.mu_law_encoding(grid, quantization_channels), quantization_channels
        ),
        "linear curve": ((grid + 1) / step).round() * step - 1,
        "facts": {
            "codes dtype, range": f"{codes.dtype}, {int(codes.min())} .. {int(codes.max())}",
            "SNR loud part, mu-law (dB)": snr(wave[:8000], back[:8000]),
            "SNR loud part, linear (dB)": snr(wave[:8000], linear[:8000]),
            "SNR quiet part, mu-law (dB)": snr(wave[quiet], back[quiet]),
            "SNR quiet part, linear (dB)": snr(wave[quiet], linear[quiet]),
            "transforms agree with functional": bool(
                torch.equal(T.MuLawEncoding(quantization_channels)(wave), codes)
                and torch.equal(T.MuLawDecoding(quantization_channels)(codes), back)
            ),
        },
    }


@demo("Gain, decibels, dither and pre-emphasis")
def levels(gain_db: float = -6.0, top_db: float = 60.0) -> dict[str, Any]:
    """Small utilities that are easy to get subtly wrong by hand.

    - gain multiplies by 10 ** (dB / 20): -6 dB is about half the amplitude.
    - amplitude_to_DB uses multiplier 10 for power and 20 for amplitude and
      can clip everything more than `top_db` below the peak, which keeps
      log spectrograms from being dominated by near-silent bins.
    - dither rounds to the 16-bit grid after adding a small offset, meant to
      turn distortion that follows the signal into a constant hiss. The 2.11
      implementation is not textbook dither: "TPDF" adds a fixed triangular
      ramp (0 up to 1 step at mid-clip and back), "RPDF" one random constant,
      and "GPDF" changes one sample of its input in place, so it is not used.
    - preemphasis boosts high frequencies (y[n] = x[n] - 0.97 x[n-1]), as
      speech front ends do; deemphasis is its exact inverse.
    """
    t = torch.arange(16000) / 16000
    tone = 0.5 * torch.sin(2 * math.pi * 440 * t)
    louder = F.gain(tone, gain_db)
    power = torch.tensor([1.0, 0.1, 1e-3, 1e-6, 1e-9])
    db = F.amplitude_to_DB(power, multiplier=10.0, amin=1e-10, db_multiplier=0.0)
    # top_db works on batches of spectrograms: it needs at least (..., freq, time).
    clipped = F.amplitude_to_DB(power.reshape(1, 1, 5), 10.0, 1e-10, 0.0, top_db=top_db).flatten()
    back = F.DB_to_amplitude(db, ref=1.0, power=1.0)
    # dither is for audio about to be stored as 16-bit integers. It expects
    # (channels, time) and draws from torch's global generator (no generator
    # argument), so it runs inside fork_rng to leave the caller's state alone.
    with torch.random.fork_rng():
        torch.manual_seed(0)
        stereo = tone.unsqueeze(0)
        dithered = {kind: F.dither(stereo, density_function=kind) for kind in ("TPDF", "RPDF")}
        shaped = F.dither(stereo, noise_shaping=True)
    emphasised = F.preemphasis(tone.unsqueeze(0), coeff=0.97)
    restored = F.deemphasis(emphasised, coeff=0.97)
    noise = torch.randn(16000, generator=torch.Generator().manual_seed(0)) * 0.1
    # Energy per frequency band: flat for white noise, tilted up after pre-emphasis.
    bands = {
        "white noise": _band_energy(noise),
        "after Preemphasis": _band_energy(T.Preemphasis(0.97)(noise.unsqueeze(0))[0]),
    }
    return {
        "facts": {
            f"gain({gain_db} dB) amplitude ratio": round(
                float(louder.abs().max() / tone.abs().max()), 4
            ),
            "10 ** (gain / 20)": round(10 ** (gain_db / 20), 4),
            "power -> dB": [round(v, 1) for v in db.tolist()],
            f"with top_db={top_db}": [round(v, 1) for v in clipped.tolist()],
            "DB_to_amplitude(dB, power=1) recovers power": bool(
                torch.allclose(back, power, rtol=1e-4)
            ),
            "AmplitudeToDB('magnitude') on 0.1": round(
                float(T.AmplitudeToDB("magnitude")(torch.tensor([0.1]))), 2
            ),
            "dither output lies on the 16-bit grid": all(
                bool(torch.allclose(d * 32768, (d * 32768).round(), atol=1e-3))
                for d in dithered.values()
            ),
            "added error RMS (TPDF, RPDF), in 16-bit steps": [
                round(float((d - stereo).pow(2).mean().sqrt() * 32768), 2)
                for d in dithered.values()
            ],
            "noise_shaping=True error RMS (16-bit steps)": round(
                float((shaped - stereo).pow(2).mean().sqrt() * 32768), 2
            ),
            "deemphasis(preemphasis(x)) == x": bool(
                torch.allclose(restored, tone.unsqueeze(0), atol=1e-4)
            ),
            "Deemphasis transform inverts too": bool(
                torch.allclose(T.Deemphasis(0.97)(emphasised), tone.unsqueeze(0), atol=1e-4)
            ),
        },
        "bands": bands,
    }


def _band_energy(wave: torch.Tensor, bands: int = 8) -> list[float]:
    """Energy of a 16 kHz signal in 8 equal bands up to Nyquist, in dB relative to the total."""
    spectrum = torch.fft.rfft(wave).abs().pow(2)
    chunks = spectrum[1:].chunk(bands)
    total = spectrum[1:].sum()
    return [round(float(10 * torch.log10(c.sum() / total)), 1) for c in chunks]
