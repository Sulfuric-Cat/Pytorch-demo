"""Check torchaudio/06's claims about pipeline bundles and datasets (no downloads)."""

from __future__ import annotations

import pytest

pytest.importorskip("torchaudio")

from torch_tour.ecosystem.torchaudio import t06_pipelines_datasets as topic
from torch_tour.env import Unavailable


def test_catalog_lists_all_bundles_offline():
    rows = {r["bundle"]: r for r in topic.bundle_catalog()}
    assert len(rows) == 40
    assert rows["WAV2VEC2_ASR_BASE_10M"]["labels"].startswith("29: -|")
    assert rows["CONVTASNET_BASE_LIBRI2MIX"]["sample_rate"] == 8000
    assert rows["HDEMUCS_HIGH_MUSDB"]["sample_rate"] == 44100
    assert rows["TACOTRON2_GRIFFINLIM_CHAR_LJSPEECH"]["sample_rate"] == 22050
    assert rows["MMS_FA"]["family"] == "forced alignment"
    assert "segment 16" in rows["EMFORMER_RNNT_BASE_LIBRISPEECH"]["features"]


@pytest.mark.parametrize("fn", ["squim", "separate"])
def test_pretrained_demos_need_the_switch(fn):
    with pytest.raises(Unavailable, match="not downloaded"):
        getattr(topic, fn)(download=False)


def test_dataset_catalog():
    rows = {r["dataset"]: r for r in topic.dataset_catalog()}
    assert len(rows) == 21
    assert rows["YESNO"]["can download"]
    assert not rows["COMMONVOICE"]["can download"]
    assert all(r["is a torch Dataset"] for r in rows.values())
    assert ":cite:" not in rows["LIBRISPEECH"]["description"]


def test_yesno_needs_the_switch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(Unavailable, match="not downloaded"):
        topic.yesno(download=False)
