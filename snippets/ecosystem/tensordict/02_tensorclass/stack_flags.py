"""List-to-stack and capture flags

From torch-tour tensordict/02, tensorclass, TypedTensorDict and non-tensor data. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t02_tensorclass.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from typing import Any

import tensordict
import torch


def _kind(td: Any, key: str) -> str:
    """The class that stores `key`: get() returns the container, td[key] the value."""
    return type(td.get(key)).__name__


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(stack_flags())
