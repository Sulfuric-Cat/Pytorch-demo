"""In place, out of place and out=

From torch-tour core/03, Indexing, joining and mutating. Runs on its own; needs torch.

Generated from src/torch_tour/core/t03_indexing.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def inplace_and_out() -> dict[str, Any]:
    """Three places a result can go: a new tensor, the input itself, or a buffer you own.

    In-place methods end in an underscore. They save an allocation, but they
    cannot change dtype or shape, and autograd forbids them where it still
    needs the old values.
    """
    x = torch.tensor([1.0, 2.0, 3.0])
    address = x.data_ptr()

    y = x.add(1)  # out of place: x is untouched
    out_of_place_new_memory = y.data_ptr() != address
    version_before = x._version

    z = x.add_(1)  # in place: returns x itself, so calls can be chained
    in_place_same_object = z is x
    # Every in-place write bumps a version counter; autograd uses it to notice
    # that a value it saved for the backward pass was overwritten.
    version_after = x._version

    x += 1  # augmented assignment on a tensor is the in-place op
    augmented_same_memory = x.data_ptr() == address
    alias = x
    x = x + 1  # this builds a new tensor and rebinds the name
    rebound = x is not alias

    # out= writes the result into an existing tensor of the right shape and
    # returns that tensor. Useful to reuse one buffer inside a loop.
    buffer = torch.empty(3)
    returned = torch.add(alias, 10, out=buffer)

    errors = {}
    try:
        torch.tensor([1, 2, 3]).add_(0.5)
    except RuntimeError as err:
        # The result would be float, but an in-place op must keep the int dtype.
        errors["int_tensor.add_(0.5)"] = str(err)
    try:
        torch.zeros(3, 1).add_(torch.ones(3, 4))
    except RuntimeError as err:
        # Broadcasting may stretch the other operand, never the one written to.
        errors["zeros(3, 1).add_(ones(3, 4))"] = str(err)
    try:
        torch.ones(3, requires_grad=True).add_(1)
    except RuntimeError as err:
        # A leaf that requires grad is a parameter: overwriting it outside
        # torch.no_grad() would hide the update from autograd.
        errors["leaf_requiring_grad.add_(1)"] = str(err)

    # copy_ is the in-place way to overwrite a tensor's values (it broadcasts
    # and casts); scatter_ is the in-place form of scatter.
    target = torch.zeros(2, 3, dtype=torch.int64)
    target.copy_(torch.tensor([1.9, 2.9, 3.9]))
    one_hot = torch.zeros(3, 4, dtype=torch.int64).scatter_(1, torch.tensor([[2], [0], [3]]), 1)
    return {
        "x.add(1) allocates": out_of_place_new_memory,
        "x.add_(1) returns x": in_place_same_object,
        "x._version before, after add_": (version_before, version_after),
        "x += 1 keeps the memory": augmented_same_memory,
        "x = x + 1 makes a new tensor": rebound,
        "torch.add(a, 10, out=buffer) is buffer": returned is buffer,
        "buffer": buffer,
        "errors": errors,
        "zeros(2, 3, int64).copy_([1.9, 2.9, 3.9])": target,
        "zeros(3, 4).scatter_(1, [[2], [0], [3]], 1)": one_hot,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(inplace_and_out())
