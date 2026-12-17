"""Check that torchao/05 shows what its comments claim about float8."""

from __future__ import annotations

import pytest

pytest.importorskip("torchao")

import torch

from torch_tour.ecosystem.torchao import t05_float8 as topic
from torch_tour.env import Unavailable


def test_formats_trade_range_for_precision():
    out = topic.float8_formats()
    rows = {r["dtype"]: r for r in out["rows"]}
    e4m3, e5m2 = rows["float8_e4m3fn"], rows["float8_e5m2"]
    assert e4m3["max"] == 448.0 and e5m2["max"] == 57344.0
    assert e4m3["eps"] < e5m2["eps"]
    assert e4m3["inf patterns"] == 0 and e5m2["inf patterns"] == 2
    # Subnormals reach below the smallest normal number.
    assert e4m3["smallest positive"] < e4m3["smallest normal"]
    casts = {c["value"]: c for c in out["casts"]}
    assert casts[100000.0]["as float8_e4m3fn"] == 448.0
    assert casts[100000.0]["as float8_e5m2"] == float("inf")


def test_rowwise_scaling_keeps_every_row():
    out = topic.scaling(spread=6.0)
    rows = out["SQNR per row (dB, clipped to [-10, 60])"]
    assert min(rows["rowwise (axiswise) scale"]) > 25
    assert rows["tensorwise scale"][0] < 10  # the smallest row underflows
    assert out["zeros after the roundtrip (underflow)"]["rowwise (axiswise) scale"] == 0


def test_recipes_expand_into_cast_configs():
    out = topic.recipes()
    table = {r["operand"]: r for r in out["cast configs"]}
    assert table["grad_output (for grad_input)"]["tensorwise"].endswith("e5m2")
    assert "axiswise" in table["weight (forward)"]["rowwise"]
    assert table["input (for grad_weight)"]["rowwise_with_gw_hp"].startswith("disabled")
    assert out["an inconsistent config"].startswith("AssertionError")
    assert out["ScalingType members"] == ["dynamic", "disabled"]


def test_convert_swaps_linears_but_keeps_float_weights():
    out = topic.convert_and_compare(recipe="tensorwise", keep_head=True)
    classes = {r["module"]: r["class"] for r in out["modules"]}
    assert classes == {"fc1": "Float8Linear", "fc2": "Float8Linear", "head": "Linear"}
    assert out["facts"]["fc1.weight dtype"] == "torch.float32"
    assert out["facts"]["relative output error"] < 0.1


def test_float8_training_follows_float32():
    threads = torch.get_num_threads()
    records = list(topic.float8_training(steps=30))
    assert records[-1].loss < records[0].loss
    assert abs(records[-1].loss - records[-1].metrics["float32 loss"]) < 0.3
    assert torch.get_num_threads() == threads  # single_thread() restored the count


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the CPU guard")
def test_speed_demo_is_guarded():
    with pytest.raises(Unavailable):
        topic.float8_speed()
