"""tensordict/02 · tensorclass, TypedTensorDict and non-tensor data.

A TensorDict accepts any key, which is flexible but invisible to editors and
type checkers. When a batch always has the same named fields, a tensorclass
(a dataclass whose instances behave like a TensorDict) or a TypedTensorDict
(a TensorDict subclass with declared fields) documents the schema and catches
missing or misspelled fields. Real data also carries strings, configuration
and tables that are not batched; tensordict stores them as non-tensor entries
with clear rules for what happens to them under indexing and stacking.

Docs: https://docs.pytorch.org/tensordict/stable/reference/tensorclass.html
      https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TypedTensorDict.html
      https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.NonTensorData.html
      https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.UnbatchedTensor.html
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import Any

import numpy as np
import torch

from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

tensordict = optional_import("tensordict")

TOPIC = Topic(
    id="tensordict/02",
    title="tensorclass, TypedTensorDict and non-tensor data",
    summary=(
        "Dataclass-style containers with a batch size (TensorClass and the @tensorclass "
        "decorator) and their class flags, TypedTensorDict with declared and inherited "
        "fields, TensorAttrs, and the four kinds of non-tensor entries (NonTensorData, "
        "NonTensorStack, MetaData, UnbatchedTensor) under indexing, stacking and reshaping, "
        "with the list-to-stack and capture flags."
    ),
    requires=("lib:tensordict",),
    apis=(
        Api("tensordict.TensorClass"),
        Api("tensordict.tensorclass"),
        Api("tensordict.is_tensorclass"),
        Api("tensordict.TensorCollection"),
        Api("tensordict.is_tensor_collection"),
        Api("tensordict.TensorClass.to_tensordict"),
        Api("tensordict.TensorClass.from_tensordict"),
        Api("tensordict.TypedTensorDict", stability="experimental"),
        Api("tensordict.TypedTensorDict.from_tensordict", stability="experimental"),
        Api("tensordict.TensorAttrs"),
        Api("tensordict.TensorDict.attrs"),
        Api("tensordict.TensorDict.to"),
        Api("tensordict.NonTensorData"),
        Api("tensordict.NonTensorDataBase"),
        Api("tensordict.NonTensorStack"),
        Api("tensordict.NonTensorStack.tolist"),
        Api("tensordict.NonTensorStack.from_list"),
        Api("tensordict.NonTensorStack.data"),
        Api("tensordict.MetaData"),
        Api("tensordict.UnbatchedTensor", stability="experimental"),
        Api("tensordict.TensorDict.set_non_tensor"),
        Api("tensordict.TensorDict.get_non_tensor"),
        Api("tensordict.TensorDict.non_tensor_items"),
        Api("tensordict.TensorDict.filter_non_tensor_data"),
        Api("tensordict.is_non_tensor"),
        Api("tensordict.is_leaf_nontensor"),
        Api("tensordict.utils.LinkedList"),
        Api("tensordict.set_list_to_stack"),
        Api("tensordict.list_to_stack"),
        Api("tensordict.set_capture_non_tensor_stack"),
        Api("tensordict.capture_non_tensor_stack"),
    ),
    docs=(
        "https://docs.pytorch.org/tensordict/stable/tutorials/tensorclass_fashion.html",
        "https://docs.pytorch.org/tensordict/stable/tutorials/tensorclass_imagenet.html",
        "https://docs.pytorch.org/tensordict/stable/reference/tensorclass.html",
    ),
)


def _kind(td: Any, key: str) -> str:
    """The class that stores `key`: get() returns the container, td[key] the value."""
    return type(td.get(key)).__name__


def _show(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return f"tensor{list(value.shape)}"
    if hasattr(value, "tolist") and not isinstance(value, np.ndarray):
        return value.tolist()
    return value


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------


@demo("A TensorClass: named fields with a batch size")
def tensorclass_basics(batch: int = 4, index: int = 1) -> dict[str, Any]:
    """Subclass TensorClass and annotate fields: you get a dataclass that indexes like a TensorDict.

    Methods live next to the data, editors autocomplete the fields, and every
    TensorDict operation (indexing, stacking, to(device), memmap) works on the
    whole instance. A field annotated `str` is stored as non-tensor data.
    """

    # Defined inside the demo because tensordict is optional: a module-level
    # subclass would need the library just to import this file.
    class Images(tensordict.TensorClass):
        pixels: torch.Tensor
        label: torch.Tensor
        source: str

        def brightness(self) -> torch.Tensor:
            # Methods see the batch like any tensor code would.
            return self.pixels.mean((-2, -1))

    g = torch.Generator().manual_seed(0)
    data = Images(
        pixels=torch.rand(batch, 8, 8, generator=g),
        label=torch.arange(batch),
        source="synthetic",
        batch_size=[batch],
    )
    one = data[index]
    stacked = torch.stack([data, data])
    out: dict[str, Any] = {
        "repr": repr(data),
        "data[index] type and label": (type(one).__name__, int(one.label)),
        "data[index].source": one.source,
        "brightness() shape": list(data.brightness().shape),
        "torch.stack([data, data]).batch_size": list(stacked.batch_size),
        "torch.cat([data, data]).batch_size": list(torch.cat([data, data]).batch_size),
        "data.reshape(2, -1).pixels.shape": list(data.reshape(2, -1).pixels.shape)
        if batch % 2 == 0
        else "batch is odd: reshape(2, -1) impossible",
        # A TensorClass subclass is a TensorCollection; to_tensordict exposes
        # the underlying TensorDict and from_tensordict wraps one back.
        "isinstance(data, TensorCollection)": isinstance(data, tensordict.TensorCollection),
        "to_tensordict() type": type(data.to_tensordict()).__name__,
        "from_tensordict round trip": type(Images.from_tensordict(data.to_tensordict())).__name__,
    }
    try:
        Images(
            pixels=torch.zeros(batch, 8, 8),
            label=torch.arange(batch + 1),
            source="x",
            batch_size=[batch],
        )
    except RuntimeError as err:
        out["a field with the wrong batch dim"] = f"RuntimeError: {str(err).splitlines()[0]}"
    return out


@demo("The @tensorclass decorator and the class flags")
def class_flags(flag: str = "none") -> dict[str, Any]:
    """Flags change how fields are cast and written. They go in brackets: TensorClass["nocast"].

    By default tensor-like values (NumPy arrays, numbers) become tensors.
    `autocast` converts to the annotated type, `nocast` stores values as
    given, `tensor_only` allows tensor fields only, `frozen` forbids
    assignment, and `shadow` allows field names that
    collide with TensorDict methods. The older `@tensorclass(...)` decorator
    takes the same flags.
    """
    base = tensordict.TensorClass if flag == "none" else tensordict.TensorClass[flag]
    out: dict[str, Any] = {}
    label: Any = "cat"
    try:

        class Record(base):
            x: torch.Tensor
            count: int
            label: str

    except TypeError as err:
        # tensor_only rejects any annotation that is not a tensor type, at
        # class definition time; it buys a faster attribute lookup.
        out["defining Record(x: Tensor, count: int, label: str)"] = f"TypeError: {err}"

        class Record(base):
            x: torch.Tensor
            count: torch.Tensor
            label: torch.Tensor

        out["redefined with tensor annotations only"] = "ok"
        label = np.array([7])

    record = Record(x=np.array([1.0, 2.0]), count=torch.tensor(3), label=label)
    out |= {
        f"{name} ({type(getattr(record, name)).__name__})": _show(getattr(record, name))
        for name in ("x", "count", "label")
    }
    try:
        record.x = torch.zeros(2)
        out["record.x = ..."] = "allowed"
    except dataclasses.FrozenInstanceError as err:
        out["record.x = ..."] = f"FrozenInstanceError: {err}"
    try:

        class Shadowing(tensordict.TensorClass["shadow"] if flag == "shadow" else base):
            sum: torch.Tensor

        out["a field named `sum`"] = f"allowed: .sum is {Shadowing(sum=torch.ones(2)).sum}"
    except AttributeError as err:
        out["a field named `sum`"] = f"AttributeError: {str(err).split('.')[0]}"

    # The decorator form: older code, same result. is_tensorclass recognises
    # both; isinstance(..., TensorCollection) only the subclass form.
    @tensordict.tensorclass
    class Decorated:
        x: torch.Tensor

    old = Decorated(x=torch.zeros(3), batch_size=[3])
    out["@tensorclass instance: is_tensorclass"] = tensordict.is_tensorclass(old)
    out["@tensorclass instance: is_tensor_collection"] = tensordict.is_tensor_collection(old)
    out["@tensorclass instance: isinstance TensorCollection"] = isinstance(
        old, tensordict.TensorCollection
    )
    return out


@demo("TypedTensorDict: declared fields on a real TensorDict")
def typed_tensordict(missing_field: bool = False) -> dict[str, Any]:
    """A TensorDict subclass with a schema: attribute access, checks and inheritance.

    Unlike a TensorClass it *is* a TensorDictBase, so `state["eta"]`,
    `**state` and code that expects a TensorDict keep working.
    from_tensordict gives typed access to existing data without copying it.
    Marked experimental in the docs.
    """

    class State(tensordict.TypedTensorDict):
        pos: torch.Tensor
        vel: torch.Tensor
        # A default for a field that a pipeline might not fill.
        mask: torch.Tensor = None

    # Inheritance adds fields to those of the parent.
    class ChargedState(State):
        charge: torch.Tensor

    out: dict[str, Any] = {}
    fields = {"pos": torch.zeros(4, 2), "vel": torch.ones(4, 2), "charge": torch.ones(4)}
    if missing_field:
        fields.pop("vel")
    try:
        state = ChargedState(**fields, batch_size=[4])
    except TypeError as err:
        out["constructor"] = f"TypeError: {err}"
        state = ChargedState(
            pos=torch.zeros(4, 2), vel=torch.ones(4, 2), charge=torch.ones(4), batch_size=[4]
        )
    out["repr"] = repr(state)
    out["state.vel is state['vel']"] = state.vel is state["vel"]
    out["isinstance(state, TensorDictBase)"] = isinstance(state, tensordict.TensorDictBase)
    out["unfilled default: state.get('mask')"] = repr(state.get("mask"))
    out["state[1:3] type"] = type(state[1:3]).__name__
    out["{**state} keys"] = list({**state})
    try:
        ChargedState(
            pos=torch.zeros(4, 2),
            vel=torch.zeros(4, 2),
            charge=torch.zeros(4),
            spin=torch.zeros(4),
            batch_size=[4],
        )
    except TypeError as err:
        out["an undeclared field"] = f"TypeError: {err}"
    plain = tensordict.TensorDict(pos=torch.zeros(4, 2), vel=torch.zeros(4, 2), batch_size=[4])
    view = State.from_tensordict(plain)
    out["from_tensordict shares memory"] = view.pos.data_ptr() == plain["pos"].data_ptr()
    return out


@demo("TensorAttrs: device, dtype and shape of every leaf")
def tensor_attrs() -> dict[str, Any]:
    """td.attrs() records each leaf's device, dtype and shape; to(attrs) applies them elsewhere.

    Useful when leaves deliberately have different dtypes (int actions, float
    observations, bool flags) and a second TensorDict must be cast to match.
    """
    reference = tensordict.TensorDict(
        obs=torch.zeros(3, 2),
        action=torch.zeros(3, dtype=torch.int64),
        done=torch.zeros(3, dtype=torch.bool),
        batch_size=[3],
    )
    attrs = reference.attrs()
    incoming = tensordict.TensorDict(
        obs=torch.zeros(3, 2, dtype=torch.float64),
        action=torch.zeros(3),
        done=torch.zeros(3),
        batch_size=[3],
    )
    # One call casts each leaf to the dtype (and device) of the matching leaf.
    cast = incoming.to(attrs)
    return {
        "attrs()['action']": repr(attrs["action"]),
        "type": type(attrs["action"]).__name__,
        "incoming dtypes": {k: str(v.dtype) for k, v in incoming.items()},
        "after incoming.to(attrs)": {k: str(v.dtype) for k, v in cast.items()},
    }


@demo("Non-tensor entries under indexing, stacking and reshaping")
def non_tensor_entries(operation: str = "td[1]") -> dict[str, Any]:
    """Four ways to store something that is not a batched tensor, four sets of rules.

    - NonTensorData: one Python value that every batch element shares; a
      string assigned to a key becomes one.
    - NonTensorStack: one value per batch element; a list assigned to a key
      becomes one.
    - MetaData: one value for the whole batch that stays one value through
      stacking and unsqueezing (when the stacked items hold the same object).
    - UnbatchedTensor: a tensor without batch dims (a lookup table) that shape
      operations leave alone.
    """
    td = tensordict.TensorDict(score=torch.arange(4.0), batch_size=[4])
    td["task"] = "walk"
    td["names"] = ["a", "b", "c", "d"]
    td["config"] = tensordict.MetaData({"lr": 0.1}, batch_size=[4])
    td["table"] = tensordict.UnbatchedTensor(torch.arange(6).reshape(2, 3))
    ops = {
        "td (as stored)": lambda: td,
        "td[1]": lambda: td[1],
        "td[1:3]": lambda: td[1:3],
        "torch.stack([td, td])": lambda: torch.stack([td, td]),
        "td.reshape(2, 2)": lambda: td.reshape(2, 2),
        "td.unsqueeze(0)": lambda: td.unsqueeze(0),
        "td.clone()": lambda: td.clone(),
    }
    result = ops[operation]()
    rows = []
    for key in ("task", "names", "config", "table"):
        value = result[key]
        rows.append(
            {
                "key": key,
                "stored as (get)": _kind(td, key),
                f"after {operation}: stored as": _kind(result, key),
                "td[key] gives": _show(value),
            }
        )
    return {
        "operation": operation,
        "batch_size": list(result.batch_size),
        "rows": rows,
        # td[key] on a stack returns a LinkedList; get() the container.
        "type(td['names'])": type(td["names"]).__name__,
        "td.get('names').tolist()": td.get("names").tolist(),
        "MetaData is the same object after clone()": td.clone()["config"] is td["config"],
        # Arithmetic touches tensors (unbatched ones too) and skips non-tensors.
        "(td + 1)['table'][0]": (td + 1)["table"][0].tolist(),
        "non-tensor keys": [k for k, _ in td.non_tensor_items()],
        "filter_non_tensor_data() keys": list(td.filter_non_tensor_data().keys()),
        "is_non_tensor(td.get('task'))": tensordict.is_non_tensor(td.get("task")),
        "is_leaf_nontensor(NonTensorStack)": tensordict.is_leaf_nontensor(
            tensordict.NonTensorStack
        ),
        "isinstance(get('task'), NonTensorDataBase)": isinstance(
            td.get("task"), tensordict.NonTensorDataBase
        ),
    }


@demo("Building non-tensor stacks and typed metadata by hand")
def non_tensor_by_hand() -> dict[str, Any]:
    """The classes can be built directly, which is how stacks of strings enter a pipeline."""
    out: dict[str, Any] = {
        'NonTensorStack("a", "b").tolist()': tensordict.NonTensorStack("a", "b").tolist(),
        "NonTensorStack.from_list(...).batch_size": list(
            tensordict.NonTensorStack.from_list(["x", "y", "z"]).batch_size
        ),
        # torch.stack of NonTensorData gives a NonTensorStack; when all values
        # are equal .data returns the single value.
        "stack of equal NonTensorData: .data": torch.stack(
            [tensordict.NonTensorData("same"), tensordict.NonTensorData("same")]
        ).data,
    }
    try:
        _ = tensordict.NonTensorStack("a", "b").data
    except AttributeError as err:
        out["stack of different values: .data"] = f"AttributeError: {err}"
    # MetaData[cls] checks the type of the value when it is created.
    try:
        tensordict.MetaData[str](1)
    except TypeError as err:
        out["MetaData[str](1)"] = f"TypeError: {err}"
    td = tensordict.TensorDict(batch_size=[2])
    td.set_non_tensor("path", "/data/run1")
    out['get_non_tensor("path")'] = td.get_non_tensor("path")
    return out


@demo("List-to-stack and capture flags")
def stack_flags() -> dict[str, Any]:
    """Two global switches decide how lists and equal values are stored. Both have one future.

    list_to_stack() is True: a list assigned to a key becomes a
    NonTensorStack. Turning it off is deprecated in 0.15; set_non_tensor is
    the way to store a list as one value. capture_non_tensor_stack() is False:
    stacking equal values keeps a stack; turning capture on is deprecated, and
    NonTensorStack.data reads the single value instead. The context managers
    below only use the supported settings, and restore the previous one.
    """
    out: dict[str, Any] = {
        "list_to_stack()": tensordict.list_to_stack(),
        "capture_non_tensor_stack()": tensordict.capture_non_tensor_stack(),
    }
    td = tensordict.TensorDict(batch_size=[3])
    # Any DeprecationWarning here would mean a deprecated mode is in use.
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        with tensordict.set_list_to_stack(True):
            td["per_item"] = ["x", "y", "z"]
        with tensordict.set_capture_non_tensor_stack(False):
            stacked = torch.stack([tensordict.NonTensorData("a")] * 3)
    td.set_non_tensor("whole_list", ["x", "y", "z"])
    out['td["per_item"] = [...]: stored as'] = _kind(td, "per_item")
    out['td[0]["per_item"]'] = td[0]["per_item"]
    out['set_non_tensor("whole_list", [...]): stored as'] = _kind(td, "whole_list")
    out['td[0]["whole_list"]'] = td[0]["whole_list"]
    out["stack of three 'a': type and .data"] = (type(stacked).__name__, stacked.data)
    out["flags unchanged afterwards"] = (
        tensordict.list_to_stack(),
        tensordict.capture_non_tensor_stack(),
    )
    return out
