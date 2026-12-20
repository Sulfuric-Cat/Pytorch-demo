"""Anatomy of a custom Function

From torch-tour core/15, Custom Function and gradient checking. Runs on its own; needs torch.

Generated from src/torch_tour/core/t15_custom_function.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.autograd import Function
from torch.autograd.function import BackwardCFunction, FunctionCtx


def function_anatomy(k: float = 0.5) -> dict[str, Any]:
    """y = exp(k·x) with a hand-written derivative, and what autograd does with it.

    `forward` computes with plain tensors (nothing inside it is recorded),
    `backward` receives dL/dy and must return dL/d(input) for every input of
    forward. `ctx` carries whatever backward needs from the forward pass.
    """
    seen: dict[str, Any] = {}

    class ScaledExp(Function):
        @staticmethod
        def forward(ctx, x, scale):
            y = torch.exp(scale * x)
            # Tensors go through save_for_backward so that autograd can check
            # they were not modified in place and can free them after backward.
            # Plain Python values may be stored as attributes.
            ctx.save_for_backward(y)
            ctx.scale = scale
            seen["type(ctx)"] = type(ctx).__name__
            seen["ctx.needs_input_grad"] = ctx.needs_input_grad
            return y

        @staticmethod
        def backward(ctx, grad_output):
            (y,) = ctx.saved_tensors
            # One return value per forward input. `scale` is a float: None.
            return grad_output * ctx.scale * y, None

    x = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64, requires_grad=True)
    # Functions are never instantiated: `apply` is the call.
    y = ScaledExp.apply(x, k)
    (ours,) = torch.autograd.grad(y.sum(), x)
    (builtin,) = torch.autograd.grad(torch.exp(k * x).sum(), x)

    class Affine(Function):
        @staticmethod
        def forward(ctx, x, w, b):
            ctx.save_for_backward(x, w)
            return x * w + b

        @staticmethod
        def backward(ctx, grad_output):
            x, w = ctx.saved_tensors
            computed = []
            grad_x = grad_w = grad_b = None
            # needs_input_grad says which inputs want a gradient at all.
            # Skipping the others saves work, e.g. for frozen parameters.
            if ctx.needs_input_grad[0]:
                grad_x = grad_output * w
                computed.append("x")
            if ctx.needs_input_grad[1]:
                grad_w = grad_output * x
                computed.append("w")
            if ctx.needs_input_grad[2]:
                grad_b = grad_output
                computed.append("b")
            seen["gradients Affine.backward computed"] = computed
            return grad_x, grad_w, grad_b

    data = torch.ones(3, dtype=torch.float64)
    w = torch.full((3,), 2.0, dtype=torch.float64, requires_grad=True)
    frozen_b = torch.zeros(3, dtype=torch.float64)
    Affine.apply(data, w, frozen_b).sum().backward()
    return {
        "y.grad_fn": y.grad_fn.name(),
        # The ctx in forward IS the graph node that later runs backward.
        "type(ctx) in forward": seen["type(ctx)"],
        "ctx is a BackwardCFunction and a FunctionCtx": (
            isinstance(y.grad_fn, BackwardCFunction),
            isinstance(y.grad_fn, FunctionCtx),
        ),
        "ctx.needs_input_grad for (x, scale)": seen["ctx.needs_input_grad"],
        "gradient from our backward": ours,
        "gradient of torch.exp(k * x)": builtin,
        "Affine(data, w, frozen_b): gradients computed": seen["gradients Affine.backward computed"],
        "w.grad": w.grad,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(function_anatomy())
