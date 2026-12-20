"""is_in, project, encode and friends

From torch-tour torchrl/01, Specs and environments. Runs on its own; needs tensordict, torch, torchrl.

Generated from src/torch_tour/ecosystem/torchrl/t01_envs_specs.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import torch
import torchrl.data as rl_data


def spec_operations(value: float = 3.5) -> dict[str, Any]:
    """The operations that keep data legal and convert between encodings.

    `project` is how a policy's raw output is pulled back inside the action
    space; `encode` turns numpy or Python values (from a simulator) into
    tensors of the right dtype; one-hot and categorical encodings of the same
    discrete action convert into each other.
    """
    d = rl_data
    box = d.Bounded(low=-2.0, high=2.0, shape=(3,))
    raw = torch.tensor([value, -value, 0.5])
    onehot = d.OneHot(n=4)
    categorical = d.Categorical(n=4)
    multi = d.MultiCategorical(nvec=[2, 3, 4])
    composite = d.Composite(
        obs=d.Unbounded(shape=(2,)), nested=d.Composite(cell=d.Categorical(9)), shape=()
    )
    # expand adds leading batch dims, which is how an env with batch_size=(8,)
    # builds its specs from a single-env description.
    batched = composite.expand(8)
    filled = batched.rand()
    # Stacked: specs of different shapes stacked along a new dim (one per agent
    # or per env); the mismatched dim shows as -1.
    stacked = torch.stack([d.Bounded(-1.0, 1.0, shape=(2,)), d.Bounded(-1.0, 1.0, shape=(3,))])
    return {
        "Bounded[-2, 2]: raw": raw,
        "is_in(raw)": bool(box.is_in(raw)),
        "project(raw) (clamps into the box)": box.project(raw),
        "MultiCategorical.project([5, -1, 2]) (clamps each category)": multi.project(
            torch.tensor([5, -1, 2])
        ),
        "Bounded.encode(numpy array) dtype": str(box.encode(raw.numpy()).dtype),
        "OneHot.encode(2)": onehot.encode(2),
        "OneHot.to_categorical(encode(2))": int(onehot.to_categorical(onehot.encode(2))),
        "Categorical.to_one_hot(1)": categorical.to_one_hot(torch.tensor(1)),
        "Categorical.enumerate() (every action)": categorical.enumerate(),
        "Categorical.cardinality()": categorical.cardinality(),
        "MultiCategorical.enumerate().shape": tuple(multi.enumerate().shape),
        "one() of Binary(3)": d.Binary(n=3).one(),
        "Composite keys (nested, leaves only)": [
            ".".join(k) if isinstance(k, tuple) else k for k in composite.keys(True, True)
        ],
        "Composite.expand(8).rand().batch_size": tuple(filled.batch_size),
        "is_in on the whole Composite": bool(batched.is_in(filled)),
        "Composite.rand_update keeps other keys": sorted(
            composite.rand_update(tensordict.TensorDict(extra=torch.ones(1))).keys()
        ),
        "Stacked spec class and shape": f"{type(stacked).__name__} {tuple(stacked.shape)}",
        "Bounded.clone() is a new object": box.clone() is not box,
        "to_numpy(zero()) type": type(box.to_numpy(box.zero())).__name__,
        "Unbounded float / int subclass": (
            f"{type(d.Unbounded(shape=(1,))).__name__} / "
            f"{type(d.Unbounded(shape=(1,), dtype=torch.int64)).__name__}"
        ),
        "UnboundedContinuous is an Unbounded": issubclass(d.UnboundedContinuous, d.Unbounded),
        "UnboundedDiscrete is an Unbounded": issubclass(d.UnboundedDiscrete, d.Unbounded),
        "DEFAULT_DONE_KEYS": list(d.DEFAULT_DONE_KEYS),
        "TensorSpec is the base of all": all(
            isinstance(s, d.TensorSpec) for s in (box, onehot, multi, composite)
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(spec_operations())
