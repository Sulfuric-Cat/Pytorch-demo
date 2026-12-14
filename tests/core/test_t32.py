"""Check that core/32 shows what its comments claim about capture, guards and controls."""

from __future__ import annotations

import pytest
import torch

from torch_tour.core import t32_compile as topic
from torch_tour.env import Unavailable, capability


def test_capture_records_the_python_calls_and_the_aten_ops():
    out = topic.captured_graph(n=4, scale=3.0)
    assert [r["target"] for r in out["dynamo nodes"] if r["op"].startswith("call")] == [
        "sin",
        "add",
        "relu",
        "mul",
    ]
    assert [r["target"] for r in out["aten nodes"] if r["op"] == "call_function"] == [
        "aten.sin.default",
        "aten.add.Tensor",
        "aten.relu.default",
        "aten.mul.Tensor",
    ]
    assert "3.0" in out["dynamo code"] and out["constant in graph"]
    assert all(out["outputs equal eager"].values())


def test_default_dynamic_generalizes_on_the_second_compile():
    rows = {r["call"]: r for r in topic.recompilation_log("None")}
    assert rows["same again"]["compiled now"] is False
    assert rows["size 4"]["compiled now"] is True
    # The second compile made the size symbolic, so a third size reuses it.
    assert rows["size 5"]["compiled now"] is False
    assert rows["dtype float64"]["compiled now"] is True
    assert rows["Python int c=3"]["compiled now"] is True
    assert rows["Python int c=4"]["compiled now"] is False
    assert rows["c as a tensor(6)"]["compiled now"] is False
    assert all(r["result correct"] for r in rows.values())


def test_dynamic_false_recompiles_for_every_size_and_constant():
    rows = {r["call"]: r for r in topic.recompilation_log("False")}
    assert rows["size 5"]["compiled now"] and rows["Python int c=4"]["compiled now"]
    assert all(r["symbolic inputs of newest graph"] == 0 for r in rows.values())


def test_strategies_order():
    out = topic.dynamic_shape_strategies(first=10, calls=4)
    c = out["compilations"]
    assert c["dynamic=False"] == 4
    assert c["dynamic=None (default)"] == 2
    for name in (
        "dynamic=True",
        "mark_dynamic(x, 0)",
        "maybe_mark_dynamic(x, 0)",
        "config dynamic_sources",
        'stance "eager_then_compile"',
    ):
        assert c[name] == 1, name
    assert "ConstraintViolationError" in out["mark_dynamic on specializing code"]


def test_recompile_limit_stops_compiling_but_stays_correct():
    out = topic.recompile_limit(limit=2, calls=5)
    assert [r["compilations so far"] for r in out["calls"]] == [1, 2, 2, 2, 2]
    assert all(r["result correct"] for r in out["calls"])
    assert "recompile_limit (2)" in out["warning"]


def test_stances():
    rows = {r["stance"]: r for r in topic.stances()}
    assert rows["default"]["new compilations"] == 1
    assert rows["force_eager"]["new compilations"] == 0
    assert rows["eager_on_recompile"]["new compilations"] == 0
    assert "fail_on_recompile" in rows["fail_on_recompile"]["outcome"]
    assert rows["eager_then_compile"]["new compilations"] == 1


def test_graph_breaks_and_their_fixes():
    out = topic.graph_breaks()
    breaks = {r["function"]: r["graph breaks"] for r in out["explain"]}
    assert breaks == {
        "branch_on_data": 1,
        "with_cond": 0,
        "with_where": 0,
        "python_side_effect": 1,
        "side_effect_moved": 0,
    }
    assert "Data-dependent branching" in out["fullgraph=True error"]


def test_flags_and_default_backend_restored():
    before = torch.compiler.get_default_backend()
    out = topic.backends_and_flags()
    flags = out["flags (is_compiling, is_dynamo_compiling, is_exporting)"]
    assert flags["plain call"] == (False, False, False)
    assert flags["torch.compile"] == (True, True, False)
    assert flags["torch.export.export"] == (True, False, True)
    assert out["after set_default_backend('eager')"] == "eager"
    assert torch.compiler.get_default_backend() == before
    assert "inductor" in out["list_backends()"]


def test_tracing_controls():
    out = topic.tracing_controls()
    ops = out["ops in each captured graph"]
    assert "opaque" in ops["allow_in_graph"][0] and "mul" not in ops["allow_in_graph"][0]
    assert len(ops["disable (two graphs)"]) == 2
    assert out["after k=5, compiled (stale)"] == [3.0, 3.0]
    assert out["after k=5, eager"] == [5.0, 5.0]


def test_polyfill_folds_to_a_constant_and_numpy_is_differentiable():
    out = topic.polyfills_and_numpy(n=4)
    assert out["polyfill agrees with zlib"]
    assert "l_x_ + 3" in out["graph code"]
    assert out["gradient through NumPy code"] == [0.0, 2.0, 4.0, 6.0]
    # Running it twice must not fail on the duplicate registration.
    assert topic.polyfills_and_numpy(n=4)["polyfill"] == "already registered in this process"


def test_nested_region_is_reused():
    out = topic.nested_regions(blocks=5)
    assert out["graphs compiled"] == 1
    assert out["invoke_subgraph calls"] == 4
    assert len(out["distinct subgraphs they call"]) == 1
    assert out["result equals eager"]


def test_dropped_guards_miss_changes():
    out = topic.guard_filters()
    attr, glob = out["change a module attribute"], out["change a global"]
    assert attr["default guards"] == {"recompiled": True, "result still correct": True}
    assert attr["skip_guard_on_all_nn_modules_unsafe"] == {
        "recompiled": False,
        "result still correct": False,
    }
    assert glob["skip_guard_on_globals_unsafe"]["result still correct"] is False
    assert out["filters"]["skip_all_guards_unsafe"]["kept"] == 0
    assert topic.SCALE == 2.0


def test_module_compile_keeps_state_dict_keys():
    out = topic.module_or_function()
    assert out["wrapped.state_dict() keys"] == ["_orig_mod.weight", "_orig_mod.bias"]
    assert out["in-place state_dict() keys"] == ["weight", "bias"]
    assert out["all three equal eager"]


def test_logs_are_captured_and_settings_restored(capfd):
    out = topic.compile_logs("recompiles")
    assert "size mismatch at index 0. expected 3, actual 4" in out["log"]
    # After the demo the artifact is off again: compiling prints nothing.
    torch.compile(lambda x: x + 1, backend="eager")(torch.ones(2))
    torch.compile(lambda x: x + 1, backend="eager")(torch.ones(3))
    torch.compiler.reset()
    assert "Recompiling" not in capfd.readouterr().err


def test_aot_compile_and_precompile_roundtrip_without_a_compiler():
    aot = topic.aot_compile_roundtrip("eager")
    assert aot["loaded result equals eager"] and "size mismatch" in aot["call with another shape"]
    pre = topic.precompile_roundtrip("eager")
    assert pre["reloaded equals eager"] and pre["works with other weights of the same structure"]
    assert pre["call with another shape"].startswith("PrecompileError")
    assert pre["empty capture"].startswith("PrecompileError")


def test_inductor_parts_are_guarded():
    if capability("inductor").ok:
        out = topic.eager_vs_inductor(elements=2000, batch=4, repeats=2)
        assert all(out["outputs equal eager"].values())
    else:
        with pytest.raises(Unavailable):
            topic.precompile_roundtrip("inductor")
        with pytest.raises(Unavailable):
            topic.aot_compile_roundtrip("inductor")
