"""Check that torchcodec/02 shows what its comments claim about audio decoding and encoding."""

from __future__ import annotations

import math

import pytest
import torch

pytest.importorskip("torchcodec")

from torch_tour.ecosystem.torchcodec import t02_audio as topic
from torch_tour.env import missing

pytestmark = pytest.mark.skipif(missing("ffmpeg") is not None, reason="needs FFmpeg")


def test_align_finds_a_known_delay():
    x = topic.test_signal(seconds=0.5)
    delayed = torch.cat([torch.zeros(2, 300), x], dim=1)
    out = topic.align(x, delayed)
    assert out["lag (samples)"] == 300
    assert out["SNR (dB)"] == math.inf


def test_formats_lossless_and_lossy():
    rows = {r["format"]: r for r in topic.formats()["rows"] if "bytes" in r}
    # 16-bit PCM quantizes floats: the error is at most 2**-16.
    assert rows["wav"]["max abs error"] <= 2**-16 + 1e-9
    assert rows["wav"]["SNR (dB)"] > 80
    assert rows["flac"]["SNR (dB)"] > rows["wav"]["SNR (dB)"]
    # Every lossy format is smaller than WAV and loses something.
    for fmt in ("mp3", "ogg", "opus", "adts", "mp4"):
        if fmt in rows:
            assert rows[fmt]["bytes"] < rows["wav"]["bytes"]
            assert not rows[fmt]["bit-exact"]
            assert rows[fmt]["SNR (dB)"] < 60
    if "adts" in rows and "mp4" in rows:
        # Raw AAC keeps the encoder's 1024 priming samples; MP4 trims them.
        assert rows["adts"]["lag (samples)"] == 1024
        assert rows["mp4"]["lag (samples)"] == 0
    if "opus" in rows:
        # Opus always runs at 48 kHz; decoding with sample_rate= brings it back.
        assert rows["opus"]["stream sample_rate"] == 48000
        assert rows["opus"]["decoded samples"] == 32000


def test_bit_rate_raises_size():
    out = topic.bit_rates(fmt="mp3")
    ok = [r for r in out["rows"] if "bytes" in r]
    sizes = [r["bytes"] for r in ok]
    assert sizes == sorted(sizes)
    assert ok[-1]["SNR (dB)"] > ok[0]["SNR (dB)"]


def test_ranges_are_sample_exact():
    facts = topic.ranges(start=0.5, stop=0.75)["facts"]
    assert facts["part.data.shape"] == (2, 4000)
    assert facts["part.pts_seconds"] == pytest.approx(0.5)
    assert facts["part.duration_seconds"] == pytest.approx(0.25)
    assert facts["part equals the same slice of the whole"]


def test_convert_resamples_and_downmixes():
    out = topic.convert(sample_rate=8000, num_channels=1)
    assert tuple(out["converted"].shape) == (1, 16000)
    assert out["facts"]["stereo to mono gain per channel"] == pytest.approx(
        1 / math.sqrt(2), abs=1e-3
    )
    assert out["facts"]["file written with to_file: rate, channels"] == "8000 Hz, 1 ch"


def test_destinations_and_wav_decoder():
    out = topic.destinations(repeats=2)
    assert out["same bytes from to_tensor, to_file_like and to_file"]
    assert out["WavDecoder equals AudioDecoder"]
    assert out["WavDecoder range [0.25, 0.5) shape"] == (2, 4000)
    assert out["WavDecoder on a FLAC file"] != "accepted"
