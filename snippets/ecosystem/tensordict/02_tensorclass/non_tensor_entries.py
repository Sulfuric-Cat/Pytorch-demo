"""Non-tensor entries under indexing, stacking and reshaping

From torch-tour tensordict/02, tensorclass, TypedTensorDict and non-tensor data. Runs on its own; needs numpy, tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t02_tensorclass.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import tensordict
import torch


def _kind(td: Any, key: str) -> str:
    """The class that stores `key`: get() returns the container, td[key] the value."""
    return type(td.get(key)).__name__


def _show(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return f"tensor{list(value.shape)}"
    if hasattr(value, "tolist") and not isinstance(value, np.ndarray):
        return value.tolist()
    return value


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(non_tensor_entries())
