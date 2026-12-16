"""Check torchaudio/04's claims about models, losses and alignment."""

from __future__ import annotations

import pytest

pytest.importorskip("torchaudio")

from torch_tour.ecosystem.torchaudio import t04_models as topic
from torch_tour.env import Unavailable


def test_zoo_counts_on_meta():
    rows = {r["factory"]: r for r in topic.model_zoo()}
    assert rows["wav2vec2_base"]["parameters (M)"] == pytest.approx(94.4, abs=0.1)
    assert rows["wav2vec2_xlsr_2b"]["parameters (M)"] > 2000
    assert "error" in rows["hubert_pretrain_base"]


def test_small_forward_passes():
    rows = {r["model"]: r for r in topic.forward_passes(names="DeepSpeech,Wav2Letter,Conformer")}
    assert rows["DeepSpeech"]["output"] == "(2, 50, 29)"
    assert rows["Wav2Letter"]["output"] == "(2, 29, 51)"
    assert rows["Conformer"]["output"] == "(2, 50, 40), lengths [50, 30]"


def test_rnnt_pieces_shapes():
    out = topic.rnnt_pieces()
    assert out["transcribe output (batch, frames / 2, dim)"] == (1, 20, 32)
    assert out["join logits (batch, frames, tokens + 1, symbols)"] == (1, 20, 5, 8)
    assert out["RNNTLoss transform equals"]


def test_rnnt_loss_falls():
    steps = list(topic.rnnt_memorise(steps=6))
    assert steps[-1].loss < steps[0].loss


def test_forced_alignment_recovers_spans():
    out = topic.forced_alignment(transcript="HELLO", noise=1.0)
    for row in out["rows"]:
        assert abs(row["start"] - row["true start"]) <= 1
        assert abs(row["end"] - row["true end"]) <= 1
    # LL stays two spans thanks to the blank between them.
    assert [r["label"] for r in out["rows"]] == list("HELLO")


def test_ctc_decoders_skip_with_reason():
    with pytest.raises(Unavailable, match="flashlight-text"):
        topic.ctc_decoders()
