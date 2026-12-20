"""Building non-tensor stacks and typed metadata by hand

From torch-tour tensordict/02, tensorclass, TypedTensorDict and non-tensor data. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t02_tensorclass.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import torch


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(non_tensor_by_hand())
