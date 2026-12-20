"""The classes behind Function

From torch-tour core/15, Custom Function and gradient checking. Runs on its own; needs torch.

Generated from src/torch_tour/core/t15_custom_function.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import torch
from torch.autograd import Function
from torch.autograd.function import (
    BackwardCFunction,
    FunctionCtx,
    FunctionMeta,
    InplaceFunction,
    NestedIOFunction,
)


def _error(fn: Callable[[], Any]) -> str:
    """Call `fn` and return the error it raises as text, exactly as torch words it."""
    try:
        fn()
    except Exception as err:
        return f"{type(err).__name__}: {err}"
    return "no error"


def function_classes() -> list[dict[str, Any]]:
    """How Function, FunctionCtx, BackwardCFunction and the legacy classes relate.

    For new code only `Function` matters. The others show up in tracebacks and
    in the docs, so it helps to know which are internal and which are leftovers.
    """

    class Square(Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            return x * x

        @staticmethod
        def backward(ctx, grad_output):
            (x,) = ctx.saved_tensors
            return 2 * x * grad_output

    class DoubleInPlace(InplaceFunction):
        @staticmethod
        def forward(ctx, x):
            ctx.mark_dirty(x)
            return x.mul_(2)

        @staticmethod
        def backward(ctx, grad_output):
            return grad_output * 2

    node = Square.apply(torch.ones(2, requires_grad=True)).grad_fn
    doubled = DoubleInPlace.apply(torch.ones(2, requires_grad=True).clone())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # The pre-0.4 calling convention: an instance with non-static methods.
        legacy = _error(lambda: NestedIOFunction()(torch.ones(1)))
    first_line = (NestedIOFunction.__doc__ or "").strip().splitlines()[0]
    return [
        {
            "class": "Function",
            "role": "base class for your own operations",
            "observed": f"type(Square) is FunctionMeta: {type(Square) is FunctionMeta}",
        },
        {
            "class": "FunctionMeta",
            "role": "metaclass: builds the node class for each Function",
            "observed": f"Square._backward_cls is {Square._backward_cls.__name__}",
        },
        {
            "class": "BackwardCFunction",
            "role": "internal: the graph node, and the ctx passed to forward and backward",
            "observed": f"isinstance(grad_fn, BackwardCFunction): {isinstance(node, BackwardCFunction)}",
        },
        {
            "class": "FunctionCtx",
            "role": "mixin with save_for_backward, mark_dirty, mark_non_differentiable, ...",
            "observed": f"issubclass(BackwardCFunction, FunctionCtx): {issubclass(BackwardCFunction, FunctionCtx)}",
        },
        {
            "class": "InplaceFunction",
            "role": "legacy: kept for backward compatibility, use Function",
            "observed": f"a subclass still works like a Function: {doubled.tolist()}",
        },
        {
            "class": "NestedIOFunction",
            "role": f"legacy: {first_line}",
            "observed": f"calling an instance: {legacy} ({len(caught)} deprecation warning)",
        },
    ]


if __name__ == "__main__":
    from pprint import pprint

    pprint(function_classes())
