"""Check that executorch/05 shows what its comments claim about the developer tools."""

from __future__ import annotations

import pytest

pytest.importorskip("executorch")
pytest.importorskip("pandas")

from torch_tour.ecosystem.executorch import t05_devtools as topic


def test_etrecord_round_trip():
    facts = topic.etrecord()["facts"]
    assert facts["is an ETRecord"]
    assert facts["exported_program"] == facts["edge_dialect_program"] == "ExportedProgram"
    assert facts["representative inputs saved"]
    assert all(size > 0 for size in facts["file sizes (bytes)"].values())


def test_profile_has_one_event_per_operator_and_run():
    out = topic.profile(runs=3)
    events = {r["event"]: r for r in out["rows"]}
    assert events["native_call_convolution.out"]["runs"] == 3
    assert events["Method::init"]["block"] == "Default"
    facts = out["facts"]
    assert facts["is an EventBlock"] and facts["is an Event"]
    assert facts["find_total_for_module (ms)"]["conv"] > 0
    assert {e["run"] for e in out["timeline"]} == {0, 1, 2}
    assert "Method::execute" in out["print_data_tabular"]


def test_delegated_events_are_marked():
    rows = topic.profile(runs=1, delegated=True)["rows"]
    assert any(r["delegated"] and r["backend"] == "XnnpackBackend" for r in rows)


def test_numeric_gap_is_tiny_for_float_portable():
    rows = topic.numeric_gap("MSE")["rows"]
    assert len(rows) >= 4
    assert all(r["gap (MSE)"] < 1e-10 for r in rows)


def test_bundled_program_catches_a_wrong_expectation():
    good = topic.bundled_program()
    assert all(v.startswith("passed") for v in good["verification"].values())
    bad = topic.bundled_program(tamper=True)["verification"]
    assert bad["case 1"].startswith("failed") and bad["case 0"].startswith("passed")
    assert good["facts"]["bundled program bytes"] > good["facts"]["plain .pte bytes"]
