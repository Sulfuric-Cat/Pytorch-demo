"""Check that executorch/04 shows what its comments claim about edge quantization."""

from __future__ import annotations

import pytest

pytest.importorskip("executorch")
pytest.importorskip("torchao")

from torch_tour.ecosystem.executorch import t04_quantization as topic


def test_configs_and_restrictions():
    out = topic.quantizer_configs()
    specs = {r["scheme"]: r for r in out["configs"]}
    assert "per_channel_symmetric" in specs["per-channel static"]["weight"]
    assert "dynamic" in specs["per-channel dynamic"]["input activation"]
    assert specs["per-channel dynamic"]["output activation"] == "none (stays float)"
    counts = out["q/dq nodes after convert"]
    assert counts["set_global"]["dequantize_per_channel"] == 3
    assert counts["set_module_name('fc1') only"]["dequantize_per_channel"] == 1
    assert counts["set_operator_type(aten.linear.default) only"]["dequantize_per_channel"] == 3


@pytest.mark.parametrize("scheme", ["per-tensor static", "per-channel dynamic"])
def test_int8_pte_is_smaller_and_as_accurate(scheme):
    rows = {r["model"].split(",")[0]: r for r in topic.float_vs_quantized(scheme=scheme, repeats=1)}
    assert rows["int8"][".pte kB"] < rows["float32"][".pte kB"] / 3
    assert abs(rows["int8"]["accuracy"] - rows["float32"]["accuracy"]) < 0.02
    assert rows["int8"]["outside the delegate"] == "nothing"
