"""Check that executorch/01 shows what its comments claim about export and .pte files."""

from __future__ import annotations

import pytest

pytest.importorskip("executorch")

from torch_tour.ecosystem.executorch import t01_export as topic


def test_edge_dialect_uses_core_aten():
    out = topic.edge_program(model="conv net")
    ops = out["operators"]
    assert "aten.linear.default" in ops["torch.export (ATen)"]
    edge = ops["to_edge (edge dialect)"]
    assert "aten.linear.default" not in edge
    assert edge["aten.permute_copy.default"] == 1 and edge["aten.addmm.default"] == 1
    assert out["facts"]["config_methods"] == ["input_size", "num_classes"]
    assert out["facts"]["outputs equal"]


def test_pte_holds_out_variants_and_constants():
    facts = topic.pte_file(batch=2)["facts"]
    assert facts["file identifier"] == "ET12"
    assert all(op.endswith(".out") for op in facts["operators the runtime must provide"])
    assert facts["constant tensors (weights)"] == 4  # two weights, two biases
    assert facts["delegates"] == 0
    bigger = topic.pte_file(batch=8)["facts"]
    assert max(bigger["planned memory arenas (bytes)"]) > max(
        facts["planned memory arenas (bytes)"]
    )


def test_greedy_planning_reuses_memory():
    greedy = topic.memory_plan(algorithm="greedy")
    naive = topic.memory_plan(algorithm="naive")
    total = naive["facts"]["sum of all tensor sizes (bytes)"]
    assert naive["facts"]["planned arena (bytes)"] == total
    assert greedy["facts"]["planned arena (bytes)"] < total
    # Tensors that share bytes in the greedy plan never live at the same time.
    rows = greedy["tensors"]
    for a in rows:
        for b in rows:
            if a is b:
                continue
            overlap_bytes = (
                a["offset"] < b["offset"] + b["bytes"] and b["offset"] < a["offset"] + a["bytes"]
            )
            overlap_time = a["first use"] <= b["last use"] and b["first use"] <= a["last use"]
            assert not (overlap_bytes and overlap_time)


def test_two_methods_in_one_program():
    out = topic.multi_method()
    facts = out["facts"]
    assert facts[".pte methods"] == ["encode", "forward"]
    assert facts["same operators for forward"]
    assert "aten.tanh.default" in out["operators per method"]["encode"]
