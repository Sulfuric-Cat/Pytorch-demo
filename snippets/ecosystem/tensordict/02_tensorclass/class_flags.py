"""The @tensorclass decorator and the class flags

From torch-tour tensordict/02, tensorclass, TypedTensorDict and non-tensor data. Runs on its own; needs numpy, tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t02_tensorclass.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import tensordict
import torch


def _show(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return f"tensor{list(value.shape)}"
    if hasattr(value, "tolist") and not isinstance(value, np.ndarray):
        return value.tolist()
    return value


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(class_flags())
