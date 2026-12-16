"""Check what opacus/04 claims about validation, DP layers, sampling and memory."""

from __future__ import annotations

import pytest

pytest.importorskip("opacus")

from torch_tour.ecosystem.opacus import t04_validation_layers as topic


def test_validator_finds_and_fixes_batchnorm_and_lstm():
    out = topic.validate_and_fix()
    assert len(out["errors"]) == 2
    assert "BatchNorm" in out["errors"][0]["message"]
    assert out["is_valid before"] is False and out["is_valid after fix"] is True
    assert out["PrivacyEngine.is_compatible before"] is False
    assert out["replaced modules"] == {
        "norm": "BatchNorm2d -> GroupNorm",
        "rnn": "LSTM -> DPLSTM",
    }
    assert out["fix_and_validate result is valid"] and out["get_compatible_module result is valid"]


def test_dp_layers_match_torch_and_give_per_sample_gradients():
    rows = {r["layer"]: r for r in topic.dp_layers()["rows"]}
    for name in ("DPLSTM", "DPGRU", "DPRNN", "DPMultiheadAttention (batch_first=False)"):
        assert rows[name]["max |output difference|"] < 1e-5
    for row in rows.values():
        assert row["max |per-sample grad - loop|"] < 1e-4
    # The batch_first=True bug: same weights, different output.
    bf = rows["DPMultiheadAttention (batch_first=True)"]
    assert bf["max |attention weight difference|"] < 1e-6
    assert bf["max |output difference|"] > 0.01


def test_packed_sequence_lengths():
    out = topic.dp_layers()
    assert out["compute_seq_lengths"] == [6, 4, 3, 1]


def test_poisson_batch_sizes_are_binomial():
    out = topic.poisson_batches(sample_rate=0.01, n=1000)
    sizes = out["DPDataLoader batch sizes"]
    assert out["batches per epoch"] == 100
    assert len(set(sizes)) > 5
    assert out["mean batch size"] == pytest.approx(10, abs=1.5)


def test_memory_manager_caps_physical_batches_and_counts_logical_steps():
    out = topic.memory_manager(logical_batch=200, max_physical=64)
    assert out["largest physical batch"] <= 64
    assert out["physical batches"] > out["optimizer steps counted by the accountant"]
    assert out["optimizer steps counted by the accountant"] == 5
