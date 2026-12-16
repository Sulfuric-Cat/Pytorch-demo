"""torchcodec/02 · Audio decoding and encoding.

Since torchaudio 2.9, reading and writing audio files is torchcodec's job.
AudioDecoder turns any FFmpeg-readable file into a float32 (channels, samples)
tensor, resampling and remixing on the way if asked; AudioEncoder writes one
back as WAV, FLAC, MP3, Vorbis, Opus, AAC and more. The demos encode a
generated signal in every format, decode it again and measure what each codec
kept, so the trade between file size and fidelity is visible and audible.

Docs: https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.decoders.AudioDecoder.html
      https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.encoders.AudioEncoder.html
      https://meta-pytorch.org/torchcodec/stable/generated_examples/decoding/audio_decoding.html
      https://meta-pytorch.org/torchcodec/stable/generated_examples/encoding/audio_encoding.html
"""

from __future__ import annotations

import dataclasses
import io
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

tc = optional_import("torchcodec")
dec = optional_import("torchcodec.decoders")
enc = optional_import("torchcodec.encoders")

_DOCS = "https://meta-pytorch.org/torchcodec/stable"
_AD = "torchcodec.decoders.AudioDecoder"
_AM = "torchcodec.decoders.AudioStreamMetadata"
_AE = "torchcodec.encoders.AudioEncoder"

TOPIC = Topic(
    id="torchcodec/02",
    title="Audio decoding and encoding",
    summary=(
        "AudioEncoder writes a generated signal as WAV, FLAC, MP3, Vorbis, Opus, AAC and more "
        "(to a file, a tensor or a file-like object); AudioDecoder and WavDecoder read it back, "
        "by range, resampled or remixed. Size, delay and round-trip error per format, and "
        "file size against fidelity as the bit rate changes."
    ),
    requires=("lib:torchcodec", "ffmpeg"),
    apis=(
        Api(_AD),
        Api(f"{_AD}.get_all_samples"),
        Api(f"{_AD}.get_samples_played_in_range"),
        Api("torchcodec.decoders.WavDecoder"),
        Api("torchcodec.decoders.WavDecoder.get_all_samples"),
        Api("torchcodec.decoders.WavDecoder.get_samples_played_in_range"),
        Api("torchcodec.AudioSamples"),
        Api("torchcodec.AudioSamples.data"),
        Api("torchcodec.AudioSamples.pts_seconds"),
        Api("torchcodec.AudioSamples.duration_seconds"),
        Api("torchcodec.AudioSamples.sample_rate"),
        Api(_AM),
        Api(f"{_AM}.sample_rate"),
        Api(f"{_AM}.num_channels"),
        Api(f"{_AM}.sample_format"),
        Api(f"{_AM}.codec"),
        Api(f"{_AM}.bit_rate"),
        Api(f"{_AM}.duration_seconds"),
        Api(f"{_AM}.duration_seconds_from_header"),
        Api(f"{_AM}.begin_stream_seconds"),
        Api(f"{_AM}.time_base"),
        Api(_AE),
        Api(f"{_AE}.to_tensor"),
        Api(f"{_AE}.to_file"),
        Api(f"{_AE}.to_file_like"),
    ),
    docs=(
        f"{_DOCS}/generated_examples/decoding/audio_decoding.html",
        f"{_DOCS}/generated_examples/encoding/audio_encoding.html",
        f"{_DOCS}/generated_examples/decoding/performance_tips.html",
    ),
)

# Container formats to try, with the codec FFmpeg picks for each. "adts" is
# raw AAC; "mp4" wraps the same AAC in an MP4 container.
FORMATS = ("wav", "flac", "wv", "aiff", "mp3", "ogg", "opus", "adts", "mp4")
LOSSY = ("mp3", "ogg", "opus", "adts", "mp4")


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


def spectrogram_db(wave: torch.Tensor, n_fft: int = 512, hop: int = 128) -> torch.Tensor:
    """Magnitude STFT in dB (frequency bins, frames), floored at -100 dB for display."""
    window = torch.hann_window(n_fft, dtype=wave.dtype)
    spec = torch.stft(wave, n_fft, hop, window=window, return_complex=True).abs()
    return 20 * torch.log10(spec.clamp_min(1e-5))


@demo(
    "Every format: size, delay and round-trip error",
    slow=True,
    requires=("ffmpeg",),
    fast={"seconds": 0.5},
)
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


@demo("Bit rate against size and fidelity", slow=True, requires=("ffmpeg",), fast={"seconds": 0.5})
def bit_rates(fmt: str = "mp3", sample_rate: int = 16000, seconds: float = 2.0) -> dict[str, Any]:
    """Sweep `bit_rate` for one lossy format and measure size and SNR.

    The encoder rounds `bit_rate` to a value it supports, so the actual
    size is the honest x axis. Waveform SNR is a crude quality measure:
    perceptual codecs keep what the ear notices, not the exact waveform.
    """
    signal = test_signal(seconds, sample_rate)
    encoder = enc.AudioEncoder(signal, sample_rate=sample_rate)
    rows: list[dict[str, Any]] = []
    images = {"input (left channel)": spectrogram_db(signal[0])}
    audio = {}
    for rate in (8_000, 16_000, 24_000, 32_000, 48_000, 64_000, 96_000, 128_000):
        try:
            data = encoder.to_tensor(fmt, bit_rate=rate)
        except RuntimeError as err:
            # Vorbis, for example, refuses very low rates for stereo input.
            rows.append({"bit_rate asked": rate, "error": str(err).strip().splitlines()[-1][-90:]})
            continue
        decoded = dec.AudioDecoder(data, sample_rate=sample_rate).get_all_samples().data
        match = align(signal, decoded)
        if rate in (16_000, 128_000):
            images[f"{fmt} at {rate // 1000} kbit/s"] = spectrogram_db(decoded[0])
            audio[f"{fmt} at {rate // 1000} kbit/s"] = data
        rows.append(
            {
                "bit_rate asked": rate,
                "bytes": data.numel(),
                "kbit/s actual": round(8 * data.numel() / seconds / 1000, 1),
                "SNR (dB)": round(match["SNR (dB)"], 2),
            }
        )
    return {
        "format": fmt,
        "rows": rows,
        "spectrograms": images,
        "audio": audio,
        "extent": (0.0, seconds, 0.0, sample_rate / 2),
    }


@demo("Decoding a range: AudioSamples and their timestamps", requires=("ffmpeg",))
def ranges(start: float = 0.5, stop: float = 0.75) -> dict[str, Any]:
    """`get_samples_played_in_range` returns only the samples between two times.

    The result is an AudioSamples: data plus pts_seconds (when the first
    returned sample plays), duration_seconds and sample_rate. Seeking in a
    compressed file decodes from the nearest packet before `start`, then
    trims, so the range is sample-exact.
    """
    signal = test_signal()
    flac = enc.AudioEncoder(signal, sample_rate=16000).to_tensor("flac")
    decoder = dec.AudioDecoder(flac)
    part = decoder.get_samples_played_in_range(start, stop)
    rest = decoder.get_samples_played_in_range(start)  # stop=None: to the end
    whole = decoder.get_all_samples()
    first = round(start * 16000)
    meta = decoder.metadata
    return {
        "whole": whole.data,
        "part": part.data,
        "start": start,
        "facts": {
            "type": type(part).__name__,
            "is a torchcodec.AudioSamples": isinstance(part, tc.AudioSamples),
            "part.data.shape": tuple(part.data.shape),
            "part.pts_seconds": part.pts_seconds,
            "part.duration_seconds": part.duration_seconds,
            "part.sample_rate": part.sample_rate,
            "to the end: duration_seconds": rest.duration_seconds,
            "whole.data.shape": tuple(whole.data.shape),
            "part equals the same slice of the whole": bool(
                torch.equal(part.data, whole.data[:, first : first + part.data.shape[1]])
            ),
            "dtype (always float32 in [-1, 1])": str(part.data.dtype),
        },
        "metadata": [
            {"field": f.name, "value": str(getattr(meta, f.name))} for f in dataclasses.fields(meta)
        ],
        "named fields": {
            "is an AudioStreamMetadata": isinstance(meta, dec.AudioStreamMetadata),
            "codec": meta.codec,
            "sample_rate": meta.sample_rate,
            "num_channels": meta.num_channels,
            "sample_format": meta.sample_format,
            "duration_seconds": meta.duration_seconds,
            "duration_seconds_from_header": meta.duration_seconds_from_header,
            "begin_stream_seconds": meta.begin_stream_seconds,
            "time_base": str(meta.time_base),
        },
    }


@demo("Resampling and remixing while decoding or encoding", requires=("ffmpeg",))
def convert(sample_rate: int = 8000, num_channels: int = 1) -> dict[str, Any]:
    """`sample_rate=` and `num_channels=` convert inside FFmpeg (libswresample).

    The decoder takes them as constructor arguments, the encoder per call
    (the output file then has that rate and layout). Downsampling removes
    everything above the new Nyquist frequency (half the rate): in the
    spectrogram the top of the chirp disappears instead of folding back.
    """
    signal = test_signal()
    wav = enc.AudioEncoder(signal, sample_rate=16000).to_tensor("wav")
    converted = dec.AudioDecoder(wav, sample_rate=sample_rate, num_channels=num_channels)
    out = converted.get_all_samples()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "small.flac"
        # The extension picks the format; the arguments pick rate and layout.
        enc.AudioEncoder(signal, sample_rate=16000).to_file(
            path, sample_rate=sample_rate, num_channels=num_channels
        )
        on_disk = dec.AudioDecoder(path).metadata
        file_bytes = path.stat().st_size
    # FFmpeg downmixes stereo to mono as (L + R) / sqrt(2), not as the mean,
    # which keeps the power of uncorrelated channels.
    mono = dec.AudioDecoder(wav, num_channels=1).get_all_samples().data[0].double()
    total = signal.double().sum(0)
    gain = float((mono * total).sum() / (total * total).sum())
    return {
        "original": signal,
        "converted": out.data,
        "sample_rate": out.sample_rate,
        # The same STFT size on both, so a bin covers rate / 512 Hz.
        "spectrogram before": spectrogram_db(signal[0]),
        "spectrogram after": spectrogram_db(out.data[0]),
        "facts": {
            "decoded shape": tuple(out.data.shape),
            "decoded sample_rate": out.sample_rate,
            "duration unchanged (s)": out.duration_seconds,
            "file written with to_file: rate, channels": (
                f"{on_disk.sample_rate} Hz, {on_disk.num_channels} ch"
            ),
            "file bytes": file_bytes,
            "stereo to mono gain per channel": round(gain, 4),
            "1 / sqrt(2)": round(1 / math.sqrt(2), 4),
        },
    }


@demo("WavDecoder, to_file_like and the three destinations", requires=("ffmpeg",))
def destinations(repeats: int = 20) -> dict[str, Any]:
    """Three ways out of an AudioEncoder and a fast path back in for WAV.

    to_file writes a path (format from the extension), to_tensor returns the
    bytes as a uint8 tensor, to_file_like writes into anything with write()
    and seek(). WavDecoder reads uncompressed WAV with its own parser instead
    of FFmpeg's machinery: same samples, much less overhead per file, but it
    cannot resample or remix and rejects anything that is not WAV.
    """
    signal = test_signal()
    encoder = enc.AudioEncoder(signal, sample_rate=16000)
    as_tensor = encoder.to_tensor("wav")
    # The format must be named for in-memory outputs: there is no extension.
    buffer = io.BytesIO()
    encoder.to_file_like(buffer, "wav")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "signal.wav"
        encoder.to_file(path)
        from_file = path.read_bytes()
    # Repeat to average out timer noise; per-file overhead is what matters
    # when a DataLoader opens thousands of short clips.
    timings = {}
    for name, cls in (("WavDecoder", dec.WavDecoder), ("AudioDecoder", dec.AudioDecoder)):
        start = time.perf_counter()
        for _ in range(repeats):
            samples = cls(as_tensor).get_all_samples()
        timings[f"{name} (ms per file)"] = round(1000 * (time.perf_counter() - start) / repeats, 3)
    wav = dec.WavDecoder(as_tensor)
    try:
        dec.WavDecoder(encoder.to_tensor("flac"))
        refused = "accepted"
    except RuntimeError as err:
        refused = str(err).strip().splitlines()[-1][-60:]
    return {
        "same bytes from to_tensor, to_file_like and to_file": (
            bytes(as_tensor.numpy()) == buffer.getvalue() == from_file
        ),
        "wav bytes": as_tensor.numel(),
        **timings,
        "WavDecoder equals AudioDecoder": bool(
            torch.equal(
                wav.get_all_samples().data, dec.AudioDecoder(as_tensor).get_all_samples().data
            )
        ),
        "WavDecoder range [0.25, 0.5) shape": tuple(
            wav.get_samples_played_in_range(0.25, 0.5).data.shape
        ),
        "WavDecoder.metadata.sample_format": wav.metadata.sample_format,
        "last decoded shape": tuple(samples.data.shape),
        "WavDecoder on a FLAC file": refused,
    }
