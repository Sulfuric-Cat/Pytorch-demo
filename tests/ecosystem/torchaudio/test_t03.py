"""Check torchaudio/03's claims about filters, effects and augmentation."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("torchaudio")

from torch_tour.ecosystem.torchaudio import t03_filters_effects as topic


def test_biquads():
    out = topic.biquads(frequency=1000.0, q=0.707, gain_db=6.0)
    facts = out["facts"]
    assert facts["biquad(cookbook lowpass) == lowpass_biquad"]
    # Q = 0.707 is the Butterworth response: -3 dB at the cutoff.
    assert facts["lowpass gain at 1000 Hz (dB)"] == pytest.approx(-3.0, abs=0.1)
    assert facts["equalizer gain at 1000 Hz (dB)"] == pytest.approx(6.0, abs=0.1)
    assert facts["allpass: largest deviation from 0 dB"] < 0.01
    low = out["responses"]["lowpass_biquad"]
    assert low[10] > -0.5 and low[-1] < -30


def test_filtfilt_has_zero_phase_and_lfilter_clamps():
    facts = topic.lfilter_vs_filtfilt(cutoff=300.0)["facts"]
    assert facts["filtfilt delay (samples)"] == 0
    assert facts["lfilter delay (samples)"] > 0
    assert facts["lfilter max on 3x input (clamp=True)"] == 1.0
    assert facts["lfilter max on 3x input (clamp=False)"] > 1.0
    assert facts["2 kHz left after filtfilt (RMS)"] < facts["2 kHz left after lfilter (RMS)"]
    assert facts["batched rows have their own coefficients"]


@pytest.mark.parametrize("effect", ["overdrive", "phaser", "flanger", "contrast", "dcshift"])
def test_effects_keep_shape(effect):
    out = topic.effects(effect=effect, amount=0.5)
    assert out["facts"]["output shape"] == (1, 32000)


def test_dcshift_moves_the_mean():
    assert topic.effects(effect="dcshift", amount=0.5)["facts"]["output mean (DC)"] > 0.2


def test_reverb_and_noise():
    facts = topic.reverb_and_noise(rt60=0.3, snr_db=5.0)["facts"]
    assert facts["convolve == fftconvolve (2000-tap response)"]
    assert facts["fftconvolve output length (N + M - 1)"] == 16000 + 4800 - 1
    assert facts["measured SNR (dB)"] == pytest.approx(5.0, abs=0.01)
    assert facts["T.Convolve(mode='valid') length (N - M + 1)"] == 16000 - 2000 + 1


def test_speed_pitch_stretch_octave():
    out = topic.speed_pitch_stretch(factor=1.25, n_steps=12)
    rows = {r["method"].split()[0]: r for r in out["rows"]}
    assert rows["speed"]["seconds"] == pytest.approx(0.8)
    assert rows["speed"]["pitch (Hz)"] == pytest.approx(550, abs=2)
    assert rows["pitch_shift"]["seconds"] == 1.0
    assert rows["pitch_shift"]["pitch (Hz)"] == pytest.approx(880, abs=2)
    assert rows["TimeStretch"]["pitch (Hz)"] == pytest.approx(440, abs=2)
    assert out["facts"]["phase_vocoder == TimeStretch"]


def test_augment_masks():
    state = torch.get_rng_state()
    facts = topic.augment(time_mask=20, freq_mask=12, iid=False)["facts"]
    assert facts["masked examples identical (iid_masks=False)"]
    assert facts["Vol(4.0) on 0.5 (clipped)"] == 1.0
    assert facts["Vol(0.25, 'power') on 0.5"] == pytest.approx(0.25)
    assert torch.equal(state, torch.get_rng_state())
    iid = topic.augment(time_mask=40, freq_mask=20, iid=True, seed=3)["facts"]
    assert not iid["masked examples identical (iid_masks=False)"]
