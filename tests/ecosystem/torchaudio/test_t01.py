"""Check torchaudio/01's claims about I/O, resampling, mu-law and levels."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("torchaudio")

from torch_tour.ecosystem.torchaudio import t01_waveforms as topic
from torch_tour.env import missing


@pytest.mark.skipif(missing("lib:torchcodec", "ffmpeg") is not None, reason="needs torchcodec")
def test_io_bridge_is_torchcodec():
    out = topic.io_bridge(frame_offset=8000, num_frames=400)
    facts = out["facts"]
    assert facts["torchaudio.load equals torchcodec AudioDecoder"]
    assert facts["load(frame_offset=8000, num_frames=400) shape"] == (2, 400)
    assert facts["load(channels_first=False) shape"] == (16000, 2)
    # bits_per_sample=8 is ignored with a warning: the file is still 16-bit.
    assert facts["save(bits_per_sample=8) actually stored"] == "s16"
    assert any("normalized float32" in w for w in out["warnings"])
    rows = {r["file"]: r for r in out["rows"]}
    assert rows["tone.flac"]["max abs error"] < 1e-4


def test_resample_prevents_aliasing():
    facts = topic.resampling(new_rate=6000)["facts"]
    assert facts["output samples"] == 6000
    # Above the new Nyquist the proper output is nearly silent, the naive one is not.
    assert facts["RMS where input > new Nyquist, resample()"] < 0.01
    assert facts["same region, naive"] > 0.2


def test_resample_transform_matches_functional():
    out = topic.resample_transform(repeats=1)
    assert out["max difference between the two"] < 1e-5
    assert out["output shape"] == (1, 16000)


def test_mu_law_wins_on_quiet_signals():
    facts = topic.mu_law(quantization_channels=256)["facts"]
    assert facts["SNR quiet part, mu-law (dB)"] > facts["SNR quiet part, linear (dB)"] + 20
    assert facts["SNR loud part, linear (dB)"] > facts["SNR loud part, mu-law (dB)"]
    assert facts["transforms agree with functional"]


def test_levels():
    state = torch.get_rng_state()
    out = topic.levels(gain_db=-6.0, top_db=60.0)
    facts = out["facts"]
    assert facts["gain(-6.0 dB) amplitude ratio"] == pytest.approx(
        facts["10 ** (gain / 20)"], abs=1e-3
    )
    assert facts["power -> dB"] == [0.0, -10.0, -30.0, -60.0, -90.0]
    assert facts["with top_db=60.0"][-1] == -60.0
    assert facts["dither output lies on the 16-bit grid"]
    assert facts["deemphasis(preemphasis(x)) == x"]
    bands = out["bands"]["after Preemphasis"]
    assert bands == sorted(bands)
    assert torch.equal(state, torch.get_rng_state())
