"""Limits of the transforms, with their real errors

From torch-tour core/17, torch.func transforms. Runs on its own; needs torch.

Generated from src/torch_tour/core/t17_func.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch.func import debug_unwrap, grad, vmap


def _error(fn: Callable[[], Any]) -> str:
    """Call `fn` and return the error it raises as text, exactly as torch words it."""
    try:
        fn()
    except Exception as err:
        return f"{type(err).__name__}: {err}"
    return "no error"


def limits() -> dict[str, Any]:
    """What `vmap` and `grad` cannot transform, and the rewrite for each.

    The transforms run your Python once with special tensors standing in for a
    whole batch (or for a value plus its derivative). Anything that needs one
    concrete number, or that changes a tensor the transform does not know
    about, cannot work.
    """
    x = torch.tensor([-1.0, 2.0, -3.0])
    batch = torch.ones(2, 3)
    seen: dict[str, str] = {}

    def branch(v: torch.Tensor) -> torch.Tensor:
        # `if` needs a single True or False, but v stands for a whole batch.
        return v if v > 0 else -v

    captured = torch.zeros(3)

    def write_into_captured(row: torch.Tensor) -> torch.Tensor:
        # `captured` is not an argument, so the transform never wrapped it:
        # it holds one row, and `row` stands for a batch of them.
        captured.copy_(row)
        return captured.sum()

    def peek(v: torch.Tensor) -> torch.Tensor:
        # print() shows the wrapper; debug_unwrap shows the tensor inside.
        # For debugging only: computing with the unwrapped value is undefined.
        seen["repr inside vmap"] = repr(v).split("(")[0]
        seen["debug_unwrap inside vmap"] = str(debug_unwrap(v))
        return v * 2

    errors = {
        "data-dependent control flow under vmap": _error(lambda: vmap(branch)(x)),
        ".item() under vmap": _error(lambda: vmap(lambda v: v.item())(x)),
        "in-place write into a captured tensor under vmap": _error(
            lambda: vmap(write_into_captured)(batch)
        ),
        "the same under grad": _error(lambda: grad(write_into_captured)(x)),
        "an operation with a data-dependent output shape": _error(
            lambda: vmap(lambda row: row.nonzero())(batch)
        ),
        "batch sizes that differ between arguments": _error(
            lambda: vmap(torch.add)(torch.ones(3), torch.ones(4))
        ),
    }
    vmap(peek)(x)
    return {
        "errors": errors,
        # The rewrite for control flow: compute both branches, select with where.
        "torch.where instead of if": vmap(lambda v: torch.where(v > 0, v, -v))(x),
        # The rewrite for mutation: build a new tensor and return it.
        "out-of-place instead of copy_": vmap(lambda row: (torch.zeros(3) + row).sum())(batch),
        **seen,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(limits())
