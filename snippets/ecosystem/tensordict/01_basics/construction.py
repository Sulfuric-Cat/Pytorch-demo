"""Nine ways to build a TensorDict

From torch-tour tensordict/01, TensorDict basics: batch size, keys, indexing. Runs on its own; needs numpy, tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t01_basics.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import tensordict
import torch
from torch import nn


@dataclass
class Transition:
    """A plain dataclass, the kind of record many RL codebases already have."""

    obs: torch.Tensor
    reward: torch.Tensor


class Pair(NamedTuple):
    """A named tuple; from_namedtuple keeps its field names as keys."""

    left: torch.Tensor
    right: torch.Tensor


def _shapes(td: Any) -> dict[str, list[int]]:
    """Full shape of every leaf, under its dotted key, for display."""
    return {
        ".".join(k) if isinstance(k, tuple) else k: list(v.shape)
        for k, v in td.items(include_nested=True, leaves_only=True)
    }


def construction(auto_batch_size: bool = True) -> dict[str, Any]:
    """Every constructor ends in the same object; they differ in where the data comes from.

    `TensorDict(...)` needs an explicit `batch_size` (empty by default), while
    the `from_*` helpers can infer one with `auto_batch_size=True`: the
    longest prefix of dimensions that every leaf shares.
    """
    TensorDict = tensordict.TensorDict
    obs, reward = torch.zeros(4, 3), torch.zeros(4, 1)
    model = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 1))
    record = np.zeros(4, dtype=[("x", np.float32), ("count", np.int64)])
    built = {
        # A dict and keyword arguments are equivalent; a nested dict becomes a
        # nested TensorDict with the same batch size.
        "TensorDict(dict, batch_size=[4])": TensorDict(
            {"obs": obs, "meta": {"reward": reward}}, batch_size=[4]
        ),
        "TensorDict(**kwargs)": TensorDict(obs=obs, reward=reward, batch_size=[4]),
        "from_dict": tensordict.from_dict(
            {"obs": obs, "reward": reward}, auto_batch_size=auto_batch_size
        ),
        # The classmethod and the function are the same thing.
        "TensorDict.from_dict(batch_dims=1)": TensorDict.from_dict(
            {"obs": obs, "reward": reward}, batch_dims=1
        ),
        # fromkeys fills every key with one value, like dict.fromkeys.
        "fromkeys": tensordict.fromkeys(["obs", ("next", "obs")], 0.0),
        # The parameters of a module, keyed by the module's attribute path. The
        # ReLU at index 1 has no parameters, so there is no key "1".
        "from_module": tensordict.from_module(model),
        # The function tensordict.from_dataclass builds a tensorclass (topic
        # 02) named after the dataclass; the TensorDict classmethod of the
        # same name builds a plain TensorDict.
        "TensorDict.from_dataclass": TensorDict.from_dataclass(
            Transition(obs, reward), auto_batch_size=auto_batch_size
        ),
        "from_dataclass (a tensorclass)": tensordict.from_dataclass(
            Transition(obs, reward), auto_batch_size=auto_batch_size
        ),
        "from_namedtuple": tensordict.from_namedtuple(
            Pair(obs, reward), auto_batch_size=auto_batch_size
        ),
        # A pytree keeps its container types in "_pytree_type" entries so that
        # to_pytree() can rebuild lists and tuples, not only dicts.
        "from_pytree": tensordict.from_pytree({"pair": (obs, reward)}),
        # NumPy structured arrays become one entry per field.
        "from_struct_array": tensordict.from_struct_array(record),
    }
    return {
        name: {"type": type(td).__name__, "batch_size": list(td.batch_size), "leaves": _shapes(td)}
        for name, td in built.items()
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(construction())
