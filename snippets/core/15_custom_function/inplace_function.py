"""In-place Functions and mark_dirty

From torch-tour core/15, Custom Function and gradient checking. Runs on its own; needs torch.

Generated from src/torch_tour/core/t15_custom_function.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch.autograd import Function


def _error(fn: Callable[[], Any]) -> str:
    """Call `fn` and return the error it raises as text, exactly as torch words it."""
    try:
        fn()
    except Exception as err:
        return f"{type(err).__name__}: {err}"
    return "no error"


def inplace_function() -> dict[str, Any]:
    """A Function that modifies its input must say so with `ctx.mark_dirty`.

    Autograd tracks in-place changes through version counters and by rewriting
    the graph of the modified tensor. A custom Function changes memory behind
    its back, so the declaration is what keeps the correctness checks working.
    """

    class AddOne(Function):
        @staticmethod
        def forward(ctx, x):
            x.add_(1)
            ctx.mark_dirty(x)
            # A dirty input must be returned as it is, the same object.
            return x

        @staticmethod
        def backward(ctx, grad_output):
            return grad_output

    class AddOneUndeclared(Function):
        @staticmethod
        def forward(ctx, x):
            x.add_(1)
            return x

        @staticmethod
        def backward(ctx, grad_output):
            return grad_output

    leaf = torch.tensor([1.0, 2.0], requires_grad=True)

    work = leaf.clone()
    out = AddOne.apply(work)
    declared = {
        "output is the input object": out is work,
        "grad_fn of the modified tensor": work.grad_fn.name(),
    }

    def stale() -> None:
        work = leaf.clone()
        square = work * work  # MulBackward0 saves `work` as it is now
        AddOne.apply(work)
        square.sum().backward()

    work = leaf.clone()
    out = AddOneUndeclared.apply(work)
    undeclared = {
        "output is the input object": out is work,
        # The tensor was changed, but its history still says "clone".
        "grad_fn of the modified tensor": work.grad_fn.name(),
    }
    return {
        "with mark_dirty": declared,
        "without mark_dirty": undeclared,
        "mark_dirty lets the engine catch a stale saved tensor": _error(stale),
        "in-place on a leaf that requires grad": _error(lambda: AddOne.apply(leaf)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(inplace_function())
