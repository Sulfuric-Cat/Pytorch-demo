"""Check torchaudio/02's claims about spectral features."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("torchaudio")

from torch_tour.ecosystem.torchaudio import t02_features as topic


def test_voice_stays_in_range():
    wave = topic.voice()
    assert wave.shape == (1, 24000)
    assert float(wave.abs().max()) == pytest.approx(0.9, abs=1e-6)


def test_feature_shapes_and_identities():
    shapes = topic.features(n_fft=512, hop_length=160, n_mels=64, n_mfcc=20)["shapes"]
    assert shapes["Spectrogram"] == (1, 257, 151)
    assert shapes["MelSpectrogram"] == (1, 64, 151)
    assert shapes["MFCC"] == (1, 20, 151)
    assert shapes["LFCC"] == (1, 20, 151)
    assert shapes["frames = 1 + samples // hop_length (center=True)"] == 151
    assert shapes["MelSpectrogram == MelScale(Spectrogram)"]
    assert shapes["functional.spectrogram == transforms.Spectrogram"]


def test_filterbanks():
    out = topic.filterbanks(n_mels=16)
    assert out["mel"].shape == (257, 16)
    centres = out["facts"]["mel filter centres (Hz)"]
    gaps = torch.tensor(centres).diff()
    # Mel filters get wider with frequency.
    assert gaps[-1] > 3 * gaps[0]
    assert out["facts"]["DCT (ortho) is orthonormal"]


def test_inversion():
    facts = topic.inversion(n_iter=4)["facts"]
    assert facts["InverseSpectrogram max error"] < 1e-5
    assert facts["functional.inverse_spectrogram equal"]
    assert facts["spectral convergence (dB), GriffinLim"] < -5


def test_descriptors():
    facts = topic.descriptors()["facts"]
    assert facts["median |pitch - true f0| in voiced frames (Hz)"] < 10
    assert facts["SpectralCentroid == spectral_centroid"]
    assert facts["SlidingWindowCmn == sliding_window_cmn"]
    after = facts["mean per coefficient after CMN (first 3)"]
    before = facts["mean per coefficient before CMN (first 3)"]
    assert abs(after[0]) < abs(before[0])


def test_vad_and_loudness():
    facts = topic.activity_and_loudness(gain_db=-6.0, lead_seconds=0.5)["facts"]
    assert facts["after vad (s)"] < facts["input seconds"]
    assert facts["after reverse-vad-reverse (s)"] < facts["after vad (s)"]
    assert facts["difference (LU)"] == pytest.approx(-6.0, abs=0.1)


def test_kaldi_frames_and_agreement():
    facts = topic.kaldi_compat(num_mel_bins=40)["facts"]
    assert (
        facts["kaldi.fbank shape (frames, mels)"][0]
        == facts["frames by Kaldi's formula 1 + (N - 400) // 160"]
    )
    assert facts["correlation of the two log-mel features"] > 0.9
