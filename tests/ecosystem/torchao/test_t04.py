"""Check that torchao/04 shows what its comments claim about PT2E quantization."""

from __future__ import annotations

import pytest

pytest.importorskip("torchao")

import torch

from torch_tour.ecosystem.torchao import t04_pt2e as topic


def test_each_stage_changes_the_graph():
    out = topic.custom_quantizer(calibration_batches=2)
    counts = out["op counts"]
    assert "HistogramObserver" not in counts["exported"]
    assert counts["prepared"]["PerChannelMinMaxObserver"] == 3
    assert counts["converted"]["dequantize_per_channel"] == 3
    assert not any("Observer" in op for op in counts["converted"])
    assert counts["converted"]["aten.linear"] == 3
    assert out["facts"]["SQNR of the logits, dB"] > 25
    assert len(out["observers"]) == out["facts"]["observers inserted by prepare"]


def test_sharing_the_relu_scale_saves_observers():
    shared = topic.custom_quantizer(calibration_batches=1, share_relu=True)
    separate = topic.custom_quantizer(calibration_batches=1, share_relu=False)
    assert (
        shared["facts"]["observers inserted by prepare"]
        < separate["facts"]["observers inserted by prepare"]
    )


def test_per_channel_observer_helps_quiet_channels():
    rows = {r["observer"]: r for r in topic.observers()["rows"]}
    assert rows["PerChannelMinMaxObserver"]["scales"] == 8
    assert (
        rows["PerChannelMinMaxObserver"]["SQNR dB, channels 1-7"]
        > rows["MinMaxObserver"]["SQNR dB, channels 1-7"] + 10
    )
    assert rows["MinMaxObserver"]["values clipped"] == 0


def test_numeric_debugger_matches_nodes():
    rows = topic.numeric_debugger()["rows"]
    names = [r["node"] for r in rows]
    assert "linear" in names and "linear_2" in names
    assert all(r["node"] == r["reference node"] == r["quantized node"] for r in rows)
    assert all(r["SQNR dB"] > 20 for r in rows)


def test_qat_graph_has_fake_quantizers_and_converts():
    records = list(topic.qat_pt2e(steps=3))
    final = records[-1].metrics
    assert final["fake quantizers"] == 7
    assert abs(final["converted accuracy"] - final["fake-quant accuracy"]) < 0.02
    assert torch.is_grad_enabled()
