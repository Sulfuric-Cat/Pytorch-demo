"""Check that core/35 shows what its comments claim about FX graphs."""

from __future__ import annotations

import pytest

from torch_tour import viz
from torch_tour.core import t35_fx as topic


def test_trace_produces_all_six_opcodes():
    out = topic.trace_and_inspect()
    assert out["opcodes used"] == [
        "call_function",
        "call_method",
        "call_module",
        "get_attr",
        "output",
        "placeholder",
    ]
    assert out["same output as the original"]
    by_name = {row["name"]: row for row in out["nodes"]}
    assert by_name["act"]["users"] == ["relu", "clamp"]
    assert by_name["clamp"]["kwargs"] == "{'min': 0}"
    assert "x : " not in out["code"]  # no mangled annotations in the generated code


def test_mermaid_has_one_node_per_fx_node_and_all_edges():
    rows = topic.trace_and_inspect()["nodes"]
    text = viz.compiler.fx_mermaid(rows)
    assert text.startswith("flowchart TB")
    assert sum(len(row["inputs"]) for row in rows) == text.count("-->")
    assert text.count(":::k_") == len(rows)


def test_hand_built_graph_runs():
    out = topic.build_by_hand(width=5)
    assert [row["op"] for row in out["nodes"]] == [
        "placeholder",
        "call_module",
        "call_function",
        "call_module",
        "output",
    ]
    assert out["runs and matches"]


@pytest.mark.parametrize("activation", ["gelu", "tanh", "sigmoid"])
def test_edit_replaces_both_relus_and_stays_valid(activation):
    out = topic.edit_graph(activation)
    assert out["activations replaced"] == 2
    assert "relu" not in out["code after"] and "clamp" not in out["code after"]
    assert out["code after"].count(activation) >= 2
    assert out["erase_node on a node that is still used"].startswith("RuntimeError")
    assert out["submodules left"] == ["l1", "l2"]
    assert out["edited module computes what the edit says"]


def test_leaf_modules_and_wrap():
    out = topic.tracers()
    assert out["default tracer: calls"] == [
        "first.linear",
        "relu",
        "second.linear",
        "relu",
        "scaled_tanh",
    ]
    assert out["Block as a leaf: calls"] == ["first", "second", "scaled_tanh"]
    assert out["inside a traced function"]["type of x"] == "Proxy"
    assert out["both graphs agree with the module"]


def test_interpreter_records_shapes_and_transformer_swaps():
    out = topic.interpret_and_transform(batch=5)
    shapes = {row["node"]: row["output shape"] for row in out["per node"]}
    assert shapes["l1"] == (5, 8) and shapes["output"] == (5, 2)
    assert out["interpreter output equals module output"]
    assert "sigmoid" in out["calls after the Transformer"]
    assert "relu" not in out["calls after the Transformer"]
    assert out["transformed module is correct"]


def test_pattern_rewrite_with_and_without_filter():
    everywhere = topic.rewrite_patterns(only_wide=False)
    assert everywhere["matches replaced"] == 2 and "clamp" not in everywhere["calls after"]
    filtered = topic.rewrite_patterns(only_wide=True)
    assert filtered["matches replaced"] == 1
    assert filtered["calls after"] == ["narrow", "relu", "clamp", "add", "wide", "relu", "mul"]
    assert everywhere["result unchanged"] and filtered["result unchanged"]


def test_passes():
    out = topic.passes_tour(batch=2)
    assert out["ShapeProp"]["l2"] == "(2, 2) torch.float32"
    assert out["split_module"] == {
        "submod_0": ["l1", "act"],
        "submod_1": ["relu", "clamp", "add", "l2", "mul"],
    }
    assert out["split result equals original"]
    assert sorted(out["partitions a function-only backend could take"]) == [
        ["add", "clamp", "relu"],
        ["mul"],
    ]
    # The constraint reordered the passes.
    assert out["PassManager ran"] == ["drop_identity_clamp", "lint"]
    assert "clamp" not in out["calls after the passes"] and out["still correct"]


def test_limits_report_real_errors():
    rows = {r["case"]: r["outcome"] for r in topic.tracing_limits()}
    assert rows["if on tensor values"].startswith("TraceError")
    assert rows["... with concrete_args={'flag': False}"] == "traced: eq, _assert, sub"
    assert rows["range(x.shape[0])"].startswith("TypeError")
    assert "torch.fx.wrap('len')" in rows["len(x)"]
    assert rows["range(3)"] == "traced: add, add, add"


def test_make_fx_sees_aten_and_decomposes():
    whole = topic.aten_tracing(decompose=False)
    split = topic.aten_tracing(decompose=True)
    assert whole["make_fx sees"][0] == "aten.silu.default"
    assert split["make_fx sees"][:2] == ["aten.sigmoid.default", "aten.mul.Tensor"]
    assert whole["symbolic_trace sees"] == ["silu", "getattr", "matmul"]
    assert whole["result equals eager"] and split["result equals eager"]
    symbolic = topic.aten_tracing(decompose=False, mode="symbolic")
    assert "size=(s" in symbolic["node.meta['val'] of the input"]


def test_shape_env_guards():
    out = topic.shape_env(a=5, b=7)
    steps = {s["operation"]: s for s in out["steps"]}
    assert steps["statically_known_true(sa + sb > sa)"]["result"] == "True"
    assert steps["statically_known_true(sa > 3)"]["result"] == "False"
    assert steps["statically_known_true(sa > 3)"]["guards so far"] == []
    assert len(steps["bool(sa + sb > 10)"]["guards so far"]) == 1
    assert len(steps["guard_int(sa)"]["guards so far"]) == 2
    assert len(out["free_symbols(sa * 2 + sb)"]) == 2


def test_all_three_producers_give_graph_modules():
    rows = topic.fx_family()
    assert all(row["is a GraphModule"] for row in rows)
    assert "call_module" in rows[0]["opcodes"]
    assert rows[2]["opcodes"] == "call_function, output, placeholder"
    assert all(call.startswith("aten.") for call in rows[2]["calls"].split(", "))
