"""Check that executorch/02 shows what its comments claim about delegation."""

from __future__ import annotations

import pytest

pytest.importorskip("executorch")

from torch_tour.ecosystem.executorch import t02_backends as topic


def test_xnnpack_takes_what_it_supports():
    out = topic.partition(with_cumsum=True)
    assert out["facts"]["outputs equal eager"]
    ids = {d["backend_id"] for d in out["delegates"].values()}
    assert ids == {"XnnpackBackend"}
    inside = [op for d in out["delegates"].values() for op in d["original operators"]]
    assert "aten.convolution.default" in inside and "aten.linear.default" in inside
    portable = out["facts"]["operators left to the portable runtime"]
    assert "aten.cumsum.default" in portable
    without = topic.partition(with_cumsum=False)["facts"]["operators left to the portable runtime"]
    assert "aten.cumsum.default" not in without


def test_to_backend_variants():
    out = topic.to_backend_paths()
    assert out["to_backend(program, partitioner)"]["returns"] == "ExportedProgram"
    whole = out["to_backend('XnnpackBackend', program, compile_specs)"]
    assert whole["returns"] == "LoweredBackendModule"
    assert whole["backend_id"] == "XnnpackBackend"
    assert whole["buffer() bytes"] > whole["processed_bytes"]


def test_portable_and_delegated_agree():
    rows = {r["variant"]: r for r in topic.portable_vs_delegated(channels=4, size=8, repeats=1)}
    assert rows["portable .pte"]["max |diff|"] < 1e-5
    assert rows["XNNPACK .pte"]["max |diff|"] < 1e-5


def test_backend_table_lists_xnnpack_as_usable():
    rows = {r["backend"]: r for r in topic.other_backends()}
    assert rows["XNNPACK"]["registered in this Python runtime"]
    assert "Core ML" in rows and "Qualcomm AI Engine (QNN)" in rows
