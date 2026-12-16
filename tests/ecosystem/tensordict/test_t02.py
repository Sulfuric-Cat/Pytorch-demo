"""Check that tensordict/02 shows what it claims about tensorclasses and non-tensor data."""

from __future__ import annotations

import warnings

import pytest

pytest.importorskip("tensordict")

import tensordict

from torch_tour.ecosystem.tensordict import t02_tensorclass as topic


def test_tensorclass_behaves_like_a_tensordict():
    out = topic.tensorclass_basics(batch=4, index=2)
    assert out["data[index] type and label"] == ("Images", 2)
    assert out["data[index].source"] == "synthetic"
    assert out["torch.stack([data, data]).batch_size"] == [2, 4]
    assert out["torch.cat([data, data]).batch_size"] == [8]
    assert out["to_tensordict() type"] == "TensorDict"
    assert out["a field with the wrong batch dim"].startswith("RuntimeError")
    assert isinstance(topic.tensorclass_basics(batch=3)["data.reshape(2, -1).pixels.shape"], str)


@pytest.mark.parametrize(
    ("flag", "x_type", "count_type"),
    [
        ("none", "Tensor", "Tensor"),
        ("autocast", "Tensor", "int"),
        ("nocast", "ndarray", "Tensor"),
    ],
)
def test_cast_flags(flag, x_type, count_type):
    out = topic.class_flags(flag=flag)
    assert f"x ({x_type})" in out and f"count ({count_type})" in out
    assert out["label (str)"] == "cat"


def test_frozen_shadow_and_tensor_only():
    assert topic.class_flags(flag="frozen")["record.x = ..."].startswith("FrozenInstanceError")
    assert topic.class_flags(flag="shadow")["a field named `sum`"].startswith("allowed")
    assert topic.class_flags(flag="none")["a field named `sum`"].startswith("AttributeError")
    only = topic.class_flags(flag="tensor_only")
    assert only["defining Record(x: Tensor, count: int, label: str)"].startswith("TypeError")
    out = topic.class_flags()
    assert out["@tensorclass instance: is_tensor_collection"]
    assert out["@tensorclass instance: isinstance TensorCollection"] is False


def test_typed_tensordict():
    out = topic.typed_tensordict()
    assert out["isinstance(state, TensorDictBase)"] and out["state.vel is state['vel']"]
    assert out["{**state} keys"] == ["pos", "vel", "charge"]
    assert out["an undeclared field"].startswith("TypeError")
    assert out["from_tensordict shares memory"]
    assert out["unfilled default: state.get('mask')"] == "None"
    missing = topic.typed_tensordict(missing_field=True)
    assert "vel" in missing["constructor"]


def test_tensor_attrs_cast_leaves():
    out = topic.tensor_attrs()
    assert out["after incoming.to(attrs)"] == {
        "obs": "torch.float32",
        "action": "torch.int64",
        "done": "torch.bool",
    }


def _rows(operation):
    out = topic.non_tensor_entries(operation=operation)
    return {row["key"]: row for row in out["rows"]}, out


def test_non_tensor_rules():
    rows, out = _rows("td[1]")
    assert rows["names"]["td[key] gives"] == "b" and rows["task"]["td[key] gives"] == "walk"
    assert rows["table"]["td[key] gives"] == "tensor[2, 3]"
    rows, _ = _rows("torch.stack([td, td])")
    assert rows["task"]["after torch.stack([td, td]): stored as"] == "NonTensorStack"
    assert rows["config"]["after torch.stack([td, td]): stored as"] == "MetaData"
    rows, _ = _rows("td.unsqueeze(0)")
    assert rows["config"]["after td.unsqueeze(0): stored as"] == "MetaData"
    assert rows["table"]["td[key] gives"] == "tensor[2, 3]"
    assert out["filter_non_tensor_data() keys"] == ["score", "table"]
    assert out["MetaData is the same object after clone()"] is False


def test_non_tensor_by_hand():
    out = topic.non_tensor_by_hand()
    assert out["stack of equal NonTensorData: .data"] == "same"
    assert out["stack of different values: .data"].startswith("AttributeError")
    assert out["MetaData[str](1)"].startswith("TypeError")


def test_stack_flags_use_supported_modes_and_restore():
    before = (tensordict.list_to_stack(), tensordict.capture_non_tensor_stack())
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        out = topic.stack_flags()
    assert out["flags unchanged afterwards"] == before
    assert out['td["per_item"] = [...]: stored as'] == "NonTensorStack"
    assert out['td[0]["whole_list"]'] == ["x", "y", "z"]
