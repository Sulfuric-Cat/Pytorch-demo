"""Check that core/33 shows what its comments claim about exported programs."""

from __future__ import annotations

import sys

import torch

from torch_tour.core import t33_export as topic


def test_weights_are_lifted_to_graph_inputs():
    out = topic.exported_program(batch=3, size=6)
    kinds = [row["kind"] for row in out["inputs"]]
    assert kinds == ["PARAMETER"] * 6 + ["BUFFER"] * 4 + ["USER_INPUT"]
    assert out["signature"]["user_inputs"] == ("x",)
    assert out["facts"]["dialect"] == "TRAINING"
    assert out["facts"]["ep.module()(x) equals model(x)"]
    assert out["facts"]["example_inputs shapes"] == [(3, 1, 6, 6)]
    # No get_attr nodes: an exported graph reads weights only through placeholders.
    assert {row["op"] for row in out["nodes"]} == {"placeholder", "call_function", "output"}
    assert next(r for r in out["nodes"] if r["name"] == "conv2d")["shape"] == "3×4×6×6"


def test_strict_rejects_what_non_strict_runs():
    rows = {(r["module"], r["strict"]): r for r in topic.strict_or_not()}
    assert rows[("CallsCLibrary", False)]["outcome"] == "exported"
    assert rows[("CallsCLibrary", True)]["outcome"].startswith("Unsupported")
    counted = rows[("CountsCalls", False)]
    # The counter was baked in as 1 and the attribute restored to 0.
    assert counted["two calls return"] == "[2.0, 2.0] then [2.0, 2.0]"
    assert counted["self.calls after export"] == 0


def test_named_dims_are_enforced_at_run_time():
    out = topic.named_dims(low=2, high=32)
    calls = out["calls"]
    assert calls["static program, batch 7"].startswith("AssertionError")
    assert calls["dynamic program, batch 7"] == "ok, output (7, 3)"
    assert "Guard failed" in calls["y is not 2 * batch"]
    assert "<= 32" in calls["batch 33, above max"]
    assert calls["batch 1, below min"].startswith("AssertionError")
    assert sorted(out["range_constraints"].values()) == ["VR[2, 32]", "VR[4, 64]"]


def test_auto_accepts_specialization_and_dynamic_does_not():
    out = topic.dim_hints()
    assert out["hints"]["Dim.STATIC on every dimension"] == "{'x': '(3, 4)', 'y': '(5, 4)'}"
    assert "s" in out["hints"]["Dim.AUTO on every dimension"]
    wrong = out["broken promises"]
    assert wrong["code specializes, Dim.AUTO"] == "{'x': '(4, 3)'}"
    assert "specialized it to be a constant (4)" in wrong["code specializes, Dim.DYNAMIC"]
    assert "n = 4" in wrong["code specializes, Dim('n')"]
    assert "m = n" in wrong["x + y with unrelated Dims"]


def test_shape_helpers_make_the_right_dims_dynamic():
    out = topic.shape_helpers()
    nested = out["ShapesCollection: input shapes"]
    assert nested["inp_others_1"] == "(6,)" and "+ 1" in nested["inp_x"]
    concat = out["AdditionalInputs: input shapes"]
    assert all(shape.endswith(", 4)") and shape.startswith("(s") for shape in concat.values())


def test_decompositions_change_the_operator_set():
    out = topic.decompositions(train_mode=True)
    counts = out["operator counts"]
    assert "aten.add_.Tensor" in counts["Training IR (export)"]
    assert out["in-place operators"]["Inference IR ({})"] == []
    assert "aten.conv2d.default" in counts["Inference IR ({})"]
    assert "aten.convolution.default" in counts["core ATen (default)"]
    assert "aten.linear.default" not in counts["core ATen (default)"]
    assert "aten.linear.default" in counts["custom: keep linear"]
    assert out["buffers_to_mutate"]["Training IR (export)"] == []
    assert len(out["buffers_to_mutate"]["core ATen (default)"]) == 3
    assert all(topic.decompositions(train_mode=False)["outputs equal (eval mode only)"].values())


def test_save_load_and_extra_files():
    out = topic.save_and_load(note="hello")
    assert out["extra file read back"] == "hello"
    assert out["loaded equals original"]
    # torch 2.15's is_pt2_package is wrong on Windows (see the demo's comment).
    assert out["is_pt2_package"] is (sys.platform != "win32")
    assert out["loaded works at another batch size"]
    assert any(name.endswith("extra/notes.txt") for name in out["is a zip file with these entries"])


def test_unflatten_restores_children_and_allows_swapping():
    out = topic.unflatten_and_swap()
    assert list(out["children"]) == ["enc", "head"]
    assert out["unflattened equals original"] and out["after swapping enc for zeros"]
    assert out["call with a different input structure, no adapter"].startswith("TypeError")
    assert out["with a FlatArgsAdapter"] == "adapt() called 1 time(s)"
    assert out["adapted result correct"]


def test_dataclass_inputs_flatten_to_named_leaves():
    out = topic.pytree_inputs()
    assert out["flat graph inputs"] == ("batch_image", "batch_mask", "extra_bias_0")
    assert out["type of the result"] == "Stats"
    assert out["total"] == [11.0, 36.0] and out["count"] == [5.0, 5.0]
    assert "register_dataclass" in out["unregistered dataclass"]


def test_refusal_cond_fix_and_draft_export(tmp_path, monkeypatch):
    monkeypatch.delenv("TORCH_TRACE", raising=False)
    out = topic.refused_and_fixed()
    assert out["export of an if on tensor data"].startswith("GuardOnDataDependentSymNode")
    assert out["with torch.cond: submodules in the graph"] == ["true_graph_0", "false_graph_0"]
    assert out["cond program follows the data"]
    assert out["draft_export: report.successful()"] is False
    assert out["draft program on the example input"]
    assert "Runtime assertion failed" in out["draft program on the other branch"]
    import os

    assert "TORCH_TRACE" not in os.environ


def test_exported_program_trains():
    records = list(topic.train_exported(steps=40))
    assert records[-1].loss < records[0].loss
    assert records[-1].metrics["bn batches tracked"] == 40.0
    assert torch.is_grad_enabled()


def test_compile_runs_what_export_refuses():
    rows = {r["question"]: r for r in topic.export_versus_compile()}
    row = rows["Untraceable code (this module)"]
    assert row["torch.compile"].startswith("runs: 2 graphs")
    assert row["torch.export"].startswith("refuses")
