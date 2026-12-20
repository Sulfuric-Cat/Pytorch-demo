"""Different keys, appending, and back to dense

From torch-tour tensordict/03, Stacking, lazy stacks and variable-size data. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t03_stacking.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import torch


def heterogeneous() -> dict[str, Any]:
    """A lazy stack can even hold samples with different keys; keys() lists the common ones.

    append and insert grow a lazy stack one sample at a time, as a rollout
    buffer would. dense_stack_tds, densify and to_padded_tensor are the ways
    back to a dense TensorDict.
    """
    a = tensordict.TensorDict(obs=torch.zeros(2))
    b = tensordict.TensorDict(obs=torch.ones(3), extra=torch.ones(1))
    stack = tensordict.lazy_stack([a, b])
    out: dict[str, Any] = {
        "repr": repr(stack),
        "keys() (common to all)": list(stack.keys()),
    }
    stack.append(tensordict.TensorDict(obs=torch.full((4,), 2.0)))
    stack.insert(0, tensordict.TensorDict(obs=torch.full((1,), 3.0)))
    out["after append and insert: batch_size"] = list(stack.batch_size)
    # densify makes every ragged entry a nested tensor; a key that only some
    # samples have is filled with empty entries for the others.
    dense = stack.densify(layout=torch.jagged)
    out["densify(): type, keys"] = (type(dense).__name__, sorted(dense.keys()))
    out["densify()['obs'].is_nested"] = dense["obs"].is_nested
    padded = dense.select("obs").to_padded_tensor(padding=-1.0)
    out["to_padded_tensor(padding=-1)['obs']"] = padded["obs"].tolist()
    equal = tensordict.lazy_stack([tensordict.TensorDict(x=torch.zeros(2)) for _ in range(3)])
    out["dense_stack_tds(equal shapes)"] = type(tensordict.dense_stack_tds(equal)).__name__
    out["contiguous() on equal shapes"] = type(equal.contiguous()).__name__
    out["to_tensordict() on equal shapes"] = type(equal.to_tensordict()).__name__
    # And the other direction: a dense TensorDict unbound into a lazy stack.
    lazy_again = tensordict.TensorDict(x=torch.zeros(3, 2), batch_size=[3]).to_lazystack(0)
    out["TensorDict.to_lazystack(0)"] = type(lazy_again).__name__
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(heterogeneous())
