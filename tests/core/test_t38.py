"""Check that core/38 shows what its comments claim about custom operators and overrides."""

from __future__ import annotations

import pytest
import torch

from torch_tour.core import t38_custom_ops as topic
from torch_tour.env import Unavailable, capability


def test_custom_op_needs_fake_and_autograd_registrations():
    out = topic.custom_op_basics(scale=3.0)
    before = out["before registrations"]
    assert "no autograd formula was registered" in before["backward"]
    assert "no fake impl registered" in before["torch.export"]
    assert out["inferred schema"].endswith("scaled_sin(Tensor x, float scale=1.) -> Tensor")
    assert out["after: grad equals scale * cos(x)"] and out["after: gradcheck"]
    assert out["after: exported operators"] == [
        out["qualified name"].replace("::", ".") + ".default"
    ]


def test_demos_can_run_twice_without_name_clashes():
    first = topic.custom_op_basics()["qualified name"]
    second = topic.custom_op_basics()["qualified name"]
    assert first != second


def test_schema_inference_rules():
    rows = {row["case"]: row["infer_schema"] for row in topic.schemas()}
    assert rows["int, list[int], list[bool]"] == (
        "f(Tensor x, SymInt n, SymInt[] dims, bool[] flags) -> Tensor"
    )
    assert rows["mutates 'out', returns None"] == "f(Tensor x, Tensor(a1!) out) -> ()"
    assert rows["no annotations"].startswith("ValueError")


def test_opcheck_finds_registration_mistakes_but_not_wrong_math():
    verdicts = topic.opcheck_matrix()["verdicts"]
    assert set(verdicts["correct"].values()) == {"pass"}
    assert verdicts["undeclared mutation"]["test_schema"] == "fail"
    assert verdicts["fake returns wrong dtype"]["test_faketensor"] == "fail"
    assert verdicts["output is a view of the input"]["test_schema"] == "fail"
    wrong = verdicts["wrong gradient formula"]
    assert all(wrong[test] == "pass" for test in topic._TESTS)
    assert wrong["gradcheck"] == "fail"


def test_vmap_autocast_and_dispatch_rules():
    out = topic.more_registrations(batch=3)
    assert out["vmap without a rule"] and out["vmap with the rule"]
    assert out["calls of the vmap rule"] == [
        {"batch_size": 3, "in_dims": (0, 0)},
        {"batch_size": 3, "in_dims": (0, None)},
    ]
    assert out["input dtypes the kernel saw (no rule, rule)"] == ["torch.float32", "torch.bfloat16"]
    assert len(out["TorchDispatchMode saw"]) == 1
    assert out["with register_torch_dispatch"][0].startswith("rule for")
    assert not torch.is_autocast_enabled("cpu")


def test_kernel_selection():
    out = topic.kernels_per_device()
    assert out["body x * 2, cpu kernel x * 3: scale(ones) on cpu"] == [3.0, 3.0]
    assert out["inside set_kernel_enabled('cpu', enabled=False)"] == [2.0, 2.0]
    assert out["after the with-block"] == [3.0, 3.0]
    assert out["call_boxed(keyset, ones, ones, alpha=3)"] == [4.0, 4.0]


def test_custom_op_makes_opaque_code_traceable():
    out = topic.in_export_and_compile(n=5)
    plain, wrapped = out["same code, called directly and as an operator"]
    assert plain["graph breaks"] > 0 and plain["torch.export"].startswith("GuardOnDataDependent")
    assert wrapped["graph breaks"] == 0 and wrapped["torch.compile graphs"] == 1
    assert wrapped["fullgraph=True"] == "compiled, equals eager: True"
    assert list(out["dynamic output size: range_constraints"]) == ["u0"]
    assert out["exported program equals eager"]


def test_library_registrations_are_scoped_to_the_library_object():
    out = topic.low_level_library()
    assert out["CPU kernel"] == [0.0, 0.5, 1.0]
    assert out["override calling the original kernel"] == [0.0, 5.0, 10.0]
    assert out["after deleting the override"] == [0.0, 0.5, 1.0]
    assert out["backward warnings without / with fallthrough"]["sign_b"] == "none"
    assert out["backward warnings without / with fallthrough"]["sign_a"] != "none"
    assert out["operator still exists after del lib"] is False


def test_tags():
    out = topic.operator_tags()
    rows = {row["operator"]: row["tags"] for row in out["tags of some aten operators"]}
    assert "inplace" in rows["aten.add_.Tensor"] and "out" in rows["aten.sin.out"]
    assert "dynamic_output_shape" in rows["aten.nonzero.default"]
    assert set(out["custom_op with tags=(torch.Tag.pointwise,)"]) == {
        "pointwise",
        "pt2_compliant_tag",
    }


def test_triton_demo_is_guarded():
    if capability("triton").ok:
        pytest.skip("Triton and a GPU are available here")
    with pytest.raises(Unavailable):
        topic.triton_custom_op()


def test_duck_type_and_subclass():
    duck = topic.duck_typed(lo=0.0, width=1.0)
    assert duck["torch.exp(interval)"].startswith("Interval(lo=[1.0")
    assert duck["torch.sin(interval): not handled"].startswith("TypeError")
    assert duck["is_tensor_like(interval)"] and not duck["is_tensor_like(3.0)"]
    sub = topic.tensor_subclass()
    assert sub["calls seen by LoggingTensor"][:3] == [
        "torch.Tensor.mul",
        "torch.Tensor.relu",
        "torch.Tensor.sum",
    ]
    assert sub["type of the result"] == "LoggingTensor" and sub["value"] == 8.0
    assert sub["calls seen by NestingTensor (indented = inside)"] == [
        "scaled_mul",
        "  torch.Tensor.mul",
    ]
    assert sub["scaled_mul result type"] == "Tensor" and sub["scaled_mul value"] == [13.0]


def test_override_lists_and_utils():
    reg = topic.override_registry()
    assert reg["overridable in total"] > 1000
    assert reg["ignored functions"] > 100
    assert reg["dummy for torch.add(1, 2) returns"] == -1
    utils = topic.utils_other()
    assert utils["swap_tensors(a, b)"]["a is the same object"]
    assert utils["swap_tensors(a, b)"]["a.dtype"] == "torch.float64"
    assert utils["optimizer still holds layer.weight"]
    assert utils["swap a tensor that has a weakref"].startswith("RuntimeError: Cannot swap t1")
    assert utils["repr after set_module"].startswith("<class 'torch_tour.public.")
    assert topic._Thing.__module__ == "torch_tour.core.t38_custom_ops"
