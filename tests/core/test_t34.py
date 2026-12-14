"""Check that core/34 shows what its comments claim about control flow and symbols."""

from __future__ import annotations

from torch_tour.core import t34_control_flow as topic


def test_eager_cond_follows_the_predicate_and_checks_both_branches():
    positive = topic.cond_eager(shift=0.5)
    negative = topic.cond_eager(shift=-0.5)
    assert positive["branch taken"].startswith("true_fn")
    assert negative["branch taken"].startswith("false_fn")
    for out in (positive, negative):
        assert out["result matches that branch"]
        assert out["gradient is 2x (true branch) or 1 (false branch)"]
        assert "expected same dtype" in out["branch that never runs returns another dtype"]


def test_export_keeps_both_branches_unless_the_predicate_is_static():
    data = topic.cond_exported("data")
    assert data["cond operators in the graph"] == 1
    assert list(data["branch subgraphs"]) == ["true_graph_0", "false_graph_0"]
    assert all(v is True for v in data["program agrees with eager on"].values())
    dynamic = topic.cond_exported("dynamic shape")
    assert dynamic["cond operators in the graph"] == 1
    assert dynamic["program agrees with eager on"]["length 3"] is True
    static = topic.cond_exported("static shape")
    assert static["cond operators in the graph"] == 0
    assert static["branch subgraphs"] == {}
    assert str(static["program agrees with eager on"]["length 3"]).startswith("AssertionError")


def test_branch_rules():
    rows = {r["rule"]: r["outcome"] for r in topic.cond_rules()}
    assert "Unmatched output spec" in rows["same structure"]
    assert "expected same dtype" in rows["same dtype"]
    assert "tensors or ints/bools only" in rows["tensor or int/bool outputs"]
    assert "input mutation" in rows["no input mutation"]
    assert "outside the scope" in rows["no side effects"]
    assert "aliasing" in rows["no aliasing of inputs"]
    assert rows["closures are fine"].startswith("ok")
    assert rows["shapes may differ"].startswith("ok")


def test_while_loop_runs_a_data_dependent_number_of_times():
    out = topic.while_loop_demo(iterations=4, exported_iterations=7)
    assert out["eager, 4 iterations"] == [16.0] * 3
    assert out["exported with 3, run with 7"] == [128.0] * 3
    assert out["subgraphs of the exported program"] == [
        "while_loop_cond_graph_0",
        "while_loop_body_graph_0",
    ]
    assert "same metadata" in out["body that changes a shape"]


def test_other_operators_match_their_plain_equivalents():
    out = topic.other_operators(n=6)
    assert out["switch: index 0..3 picks"] == ["cos", "sin", "zeros", "zeros"]
    assert out["scan equals cumsum"] and out["associative_scan equals cumprod"]
    assert out["map: output shape"] == (3, 4)
    assert out["scan nodes in the exported graph"] == 1
    assert out["exported scan on twice the length"]


def test_symbolic_arithmetic_builds_expressions_with_matching_hints():
    rows = {r["expression"]: r for r in topic.symbolic_numbers(rows=3, cols=5)}
    assert rows["x.shape[0]"]["type while tracing"] == "SymInt"
    assert rows["n > m"]["type while tracing"] == "SymBool"
    assert rows["torch.sym_float(n) / 2"]["type while tracing"] == "SymFloat"
    assert rows["torch.sym_max(n, m)"]["symbolic value"].startswith("Max(")
    assert rows["torch.sym_sqrt(n)"]["type while tracing"] == "SymFloat"
    for row in rows.values():
        assert row["hint"] == row["same with Python numbers"], row


def test_a_python_branch_on_a_size_leaves_a_guard():
    out = topic.symbols_and_guards(batch=3)
    assert len(out["guards after `if t.shape[0] > 2`"]) == 1
    assert out["guards after `if t.shape[0] > 2`"][0].endswith("> 2")
    assert out["guards with torch.sym_ite instead"] == []
    assert out["graph inputs"] == ["TensorArgument", "SymIntArgument"]
    assert "VR[2, 10]" in out["range_constraints"].values()


def test_check_turns_a_data_dependent_error_into_a_runtime_assert():
    out = topic.data_dependent(threshold=4)
    assert out["if on n.item()"].startswith("GuardOnDataDependentSymNode")
    assert out["with torch._check: range of u0"] == {"u0": "VR[5, int_oo]"}
    assert out["checked program, n above the threshold"] == [2.0, 2.0, 2.0]
    assert "Runtime assertion failed" in out["checked program, n at the threshold"]
    assert out["with guard_or_false: operators"] == ["item.default", "mul.Tensor"]


def test_constraints_narrow_the_range():
    out = topic.constrain_ranges(upper=7)
    ranges = out["range of k = n.item() in an exported program"]
    assert ranges["nothing"]["u0"] == "VR[-int_oo, int_oo]"
    assert ranges["sym_constrain_range(k, min=1, max=7)"]["u0"] == "VR[1, 7]"
    assert ranges["sym_constrain_range_for_size(k, max=7)"]["u0"] == "VR[0, 7]"
    assert ranges["_check(k >= 0)"]["u0"] == "VR[0, int_oo]"
    eager = out["eager"]
    assert eager["sym_constrain_range(5, min=1, max=10)"] == "passes"
    assert "Invalid value range" in eager["sym_constrain_range(50, min=1, max=10)"]
    assert eager["_check(False, lambda: 'my message')"] == "RuntimeError: my message"
