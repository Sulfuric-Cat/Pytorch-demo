"""Check that executorch/03 shows what its comments claim about the Python runtime."""

from __future__ import annotations

import pytest

pytest.importorskip("executorch")

from torch_tour.ecosystem.executorch import t03_runtime as topic


def test_pte_matches_eager_and_reports_planned_sizes():
    out = topic.load_and_run(batch=3)
    meta = out["MethodMeta"]
    assert meta["num_inputs"] == 1 and meta["num_outputs"] == 1
    assert meta["inputs"][0]["sizes"] == (32, 8)  # the upper bound, not the batch
    assert meta["inputs"][0]["nbytes"] == 32 * 8 * 4
    facts = out["facts"]
    assert facts["max |pte - eager|"] < 1e-5
    assert facts["outputs"].endswith("(3, 3)")
    assert (
        facts["is an OperatorRegistry"]
        and facts["registered operators (OperatorRegistry.operator_names)"] > 100
    )


def test_batches_beyond_the_bound_are_refused():
    calls = topic.dynamic_batch(max_batch=8)["calls"]
    assert calls["batch 8"].startswith("ok")
    assert calls["batch 9"].startswith("RuntimeError")


def test_damaged_files_fail_to_load():
    out = topic.verification()
    assert out["intact, Verification.Minimal"] == "loaded"
    assert "too small" in out["truncated to 100 bytes"]
    assert out["one byte flipped, InternalConsistency"].startswith("RuntimeError")


def test_child_process_reproduces_the_output():
    out = topic.fresh_process()
    assert out["returncode"] == 0
    assert out["max |child - eager|"] < 1e-5
