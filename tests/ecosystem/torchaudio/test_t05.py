"""Check torchaudio/05's claims about beamforming and metrics."""

from __future__ import annotations

import pytest

pytest.importorskip("torchaudio")

from torch_tour.ecosystem.torchaudio import t05_multichannel as topic


def test_mvdr_improves_snr_and_forms_agree():
    out = topic.beamforming(interferer_db=0.0, diffuse_db=-25.0)
    rows = {r["method"]: r for r in out["rows"]}
    assert rows["mvdr_weights_souden"]["gain over mic 0 (dB)"] > 5
    # Functional and module forms of the same solution give the same result.
    assert rows["SoudenMVDR"]["output SNR (dB)"] == pytest.approx(
        rows["mvdr_weights_souden"]["output SNR (dB)"], abs=0.1
    )
    assert rows["MVDR(solution='ref_channel')"]["output SNR (dB)"] == pytest.approx(
        rows["SoudenMVDR"]["output SNR (dB)"], abs=0.1
    )
    facts = out["facts"]
    assert facts["PSD matrix shape (freq, channel, channel)"] == (257, 2, 2)
    assert facts["PSD transform == functional psd"]
    assert facts["PSD matrices are Hermitian"]


def test_edit_distance_and_wer():
    out = topic.edit_distances("the cat sat on the mat", "the cat sit on mat")
    assert out["word edits"] == 2
    assert out["edit_distance('kitten', 'sitting')"] == 3
    assert out["WER for reference 'yes', hypothesis 'no no no'"] == 3


def test_frechet_matches_closed_form():
    out = topic.frechet(shift=1.0, scale=1.0, dim=8, samples=4000)
    assert out["same distribution"] < 0.1
    assert out["shifted by 1.0, scaled by 1.0"] == pytest.approx(
        out["closed form for these Gaussians"], rel=0.1
    )
    assert out["curve"] == sorted(out["curve"])
