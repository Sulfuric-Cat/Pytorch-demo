"""Accumulating into the engine's gradient buffer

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


def grad_buffers() -> dict[str, Any]:
    """`ctx.input_grad_buffers`: add a gradient in place instead of returning it.

    When a tensor is used in several places, the engine sums the gradients from
    each use in a buffer. A custom backward may write its contribution straight
    into that buffer and return None, which avoids allocating one more
    gradient-sized tensor. The buffer only exists if another use ran first, so
    the code must always keep the ordinary path too.
    """
    seen: list[str] = []

    class Double(Function):
        @staticmethod
        def forward(ctx, x):
            return x * 2

        @staticmethod
        def backward(ctx, grad_output):
            (buffer,) = ctx.input_grad_buffers
            if buffer is None:
                seen.append("no buffer yet: returned a new tensor")
                return grad_output * 2
            seen.append(f"buffer held {buffer.tolist()}: added in place, returned None")
            # Valid only during this call: mutate it now, do not keep it.
            buffer.add_(grad_output, alpha=2)
            return None

    x = torch.tensor([1.0, 2.0], requires_grad=True)
    # Which use runs first in backward decides whether a buffer exists. Both
    # orders must give 5 + 2 = 7.
    ((x * 5).sum() + Double.apply(x).sum()).backward()
    first = x.grad.clone()
    x.grad = None
    (Double.apply(x).sum() + (x * 5).sum()).backward()
    return {
        "what backward saw": seen,
        "x.grad, other use built first": first,
        "x.grad, Double built first": x.grad,
        "reading the buffers outside backward": _error(
            lambda: Double.apply(x).grad_fn.input_grad_buffers
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(grad_buffers())
