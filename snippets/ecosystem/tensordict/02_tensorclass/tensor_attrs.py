"""TensorAttrs: device, dtype and shape of every leaf

From torch-tour tensordict/02, tensorclass, TypedTensorDict and non-tensor data. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t02_tensorclass.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import torch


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(tensor_attrs())
