"""Check that core/39 shows what its comments claim about the profiler and the FLOP counter."""

from __future__ import annotations

import pytest

from torch_tour.core import t39_profiler as topic
from torch_tour.env import Unavailable, capability
from torch_tour.viz import perf


def test_labels_and_operators_are_in_the_table():
    out = topic.profile_operators(top=100)
    rows = {row["name"]: row for row in out["rows"]}
    assert {"forward", "backward", "aten::conv2d"} <= set(rows)
    assert "CPU" in out["activities"]
    # A label's total time contains its callees, its self time does not.
    assert rows["forward"]["total CPU ms"] >= rows["forward"]["self CPU ms"]
    assert rows["aten::conv2d"]["calls"] == 2
    assert "Self CPU %" in out["table"]


def test_timeline_nesting():
    events = topic.profiler_timeline(max_depth=4)["events"]
    by_name = {}
    for e in events:
        by_name.setdefault(e["name"], e)
    assert by_name["forward"]["depth"] == 0 and by_name["forward"]["kind"] == "label"
    assert by_name["Sequential_0"]["kind"] == "module" and by_name["Sequential_0"]["depth"] == 1
    assert by_name["Conv2d_0"]["depth"] == 2
    assert by_name["aten::conv2d"]["depth"] == 3
    # A child starts inside its parent.
    parent, child = by_name["Conv2d_0"], by_name["aten::conv2d"]
    assert parent["start ms"] <= child["start ms"]
    assert max(e["depth"] for e in events) <= 4
    # Without with_stack there are no module rows and the operators move up.
    plain = topic.profiler_timeline(modules=False)["events"]
    assert not [e for e in plain if e["kind"] == "module"]
    assert next(e for e in plain if e["name"] == "aten::conv2d")["depth"] == 1
    assert perf.profiler_timeline(events).get_axes()


def test_no_grad_lowers_the_memory_peak():
    grad = topic.memory_profile()
    no_grad = topic.memory_profile(no_grad=True)
    assert grad["live bytes at the end"] == 0 and no_grad["live bytes at the end"] == 0
    assert no_grad["peak live bytes"] < grad["peak live bytes"]
    # The first convolution's output: 8 x 8 x 32 x 32 float32 values.
    assert any(p["change bytes"] == 8 * 8 * 32 * 32 * 4 for p in grad["timeline"])
    assert any(row["name"] == "[memory]" for row in grad["rows"])


def test_shapes_stacks_flops():
    out = topic.shapes_stacks_flops(batch=8, size=32)
    shapes = [row["input shapes"] for row in out["conv2d grouped by input shape"]]
    assert len(shapes) == 2 and shapes[0].startswith("[[8, 3, 32, 32]")
    stack = out["python stack of the first conv2d (innermost first)"]
    assert "nn.Module: Conv2d_0" in stack and "nn.Module: Sequential_0" in stack
    assert stack.index("nn.Module: Conv2d_0") < stack.index("nn.Module: Sequential_0")
    modules = [row["module"] for row in out["time per module"]]
    assert modules[:2] == ["Sequential_0", "Conv2d_0"] and "Linear_0" in modules
    # One multiply-add counts as two FLOPs: batch x in_features x out_features x 2.
    flops = out["flops by operator (with_flops)"]
    assert set(flops) == {"aten::conv2d", "aten::addmm"}
    assert flops["aten::addmm"] == 8 * 16 * 10 * 2
    assert out["with_modules=True warns"].startswith("FutureWarning")


def test_export():
    out = topic.export_traces()
    assert out["chrome trace bytes"] > 1000 and out["trace events"] > 10
    assert out["metadata: model"] == "small CNN"
    assert out["metadata: config"] == {"batch": 8, "size": 32}
    assert out["second export of the same profile"].startswith("RuntimeError")
    assert out["export_stacks lines"] > 0
    assert len(out["trace id"]) == 32


def test_schedule_actions_and_trace_files():
    steps = list(topic.scheduled_profiling(steps=10, wait=1, warmup=1, active=2, repeat=2))
    actions = [s["action"] for s in steps]
    # skip_first=1, then (wait, warmup, record, record+save) twice, then nothing.
    assert actions == [
        "NONE",
        "NONE",
        "WARMUP",
        "RECORD",
        "RECORD_AND_SAVE",
        "NONE",
        "WARMUP",
        "RECORD",
        "RECORD_AND_SAVE",
        "NONE",
    ]
    assert [w["ready at step"] for w in steps[-1]["windows"]] == [5, 9]
    assert steps[-1]["trace files"] == 2
    assert steps[-1]["last file"].startswith("tour.")
    assert steps[-1]["last file"].endswith(".pt.trace.json")
    assert steps[-1]["loss"] < steps[0]["loss"]
    assert perf.schedule_strip(actions).get_axes()


def test_toggle_skips_the_region():
    out = topic.toggle_collection()
    assert out["aten::mm recorded"] and out["aten::fft_fft recorded"]
    assert out["aten::linalg_svd recorded (collection was off)"] is False
    assert "aten::mm" in out["manual start/stop recorded"]


def test_execution_trace_records_shapes():
    out = topic.execution_trace(batch=4, size=16)
    assert out["nodes"] > 10
    assert out["conv2d input shapes"].startswith("[[4, 3, 16, 16]")


def test_flop_counts_match_the_formulas():
    out = topic.flop_counts(batch=1, size=32, width=8)
    per = out["per module"]
    # Convolution: output elements x input channels x kernel area x 2 (multiply and add).
    assert per["Sequential.0"] == 8 * 32 * 32 * 3 * 9 * 2
    assert per["Sequential.3"] == 16 * 16 * 16 * 8 * 9 * 2
    assert per["Sequential.7"] == 16 * 10 * 2
    assert out["total flops"] == sum(v for k, v in per.items() if "." in k)
    assert "aten.convolution" in out["table"]
    # FLOPs scale with the batch.
    assert topic.flop_counts(batch=4)["total flops"] == 4 * out["total flops"]


def test_custom_formula():
    out = topic.custom_flop_formula(rows=3, cols=5, dim=7)
    assert out["flops without a formula"] == 0
    assert out["flops with custom_mapping"] == 3 * 5 * 7 * 2
    assert out["flops after register_flop_formula"] == 3 * 5 * 7 * 2
    # Calling it again must not trip over the duplicate-registration check.
    again = topic.custom_flop_formula()
    assert again["flops after register_flop_formula"] == again["expected rows * cols * 2 * dim"]


def test_accelerator_profile_is_guarded():
    from torch_tour import gui

    result = gui.run(topic.accelerator_profile)
    if capability("accelerator").ok:
        assert result and "self device ms" in result[0]
    else:
        assert isinstance(result, Unavailable)


def test_configs_and_itt():
    configs = topic.activity_configs()
    assert "DEVICE_STOPPED" in configs["ProfilerAction members"]
    assert configs["ProfilerActivity members"].startswith("CPU")
    try:
        assert topic.itt_annotations()["itt.is_available()"] is True
    except Unavailable:
        pytest.skip("no ITT in this build")
