"""Telling autograd about outputs: non-differentiable, undefined, and gradient dtype

From torch-tour core/15, Custom Function and gradient checking. Runs on its own; needs torch.

Generated from src/torch_tour/core/t15_custom_function.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.autograd import Function


def output_marks() -> dict[str, Any]:
    """`mark_non_differentiable`, `set_materialize_grads` and `set_output_grad_dtype`.

    A Function with several outputs has to say which of them carry gradients,
    and can choose how the gradients of unused outputs arrive in backward.
    """
    seen: dict[str, Any] = {}

    class Sort(Function):
        @staticmethod
        def forward(ctx, x):
            values, index = x.sort()
            # Integer indices cannot carry a gradient. Marking the output keeps
            # requires_grad False on it and saves the engine from tracking it.
            ctx.mark_non_differentiable(index)
            ctx.save_for_backward(index)
            return values, index

        @staticmethod
        def backward(ctx, grad_values, grad_index):
            (index,) = ctx.saved_tensors
            # Route each sorted position's gradient back to where it came from.
            return torch.zeros_like(grad_values).index_add_(0, index, grad_values)

    x = torch.tensor([3.0, 1.0, 2.0], requires_grad=True)
    values, index = Sort.apply(x)
    (values * torch.tensor([1.0, 10.0, 100.0])).sum().backward()

    def two_outputs(materialize: bool) -> type[Function]:
        class Split(Function):
            @staticmethod
            def forward(ctx, x):
                # False: an output nobody used arrives as None instead of a
                # tensor of zeros that backward would add and multiply for nothing.
                ctx.set_materialize_grads(materialize)
                return x * 2, x * 3

            @staticmethod
            def backward(ctx, g_double, g_triple):
                seen[materialize] = (
                    "None" if g_double is None else str(g_double.tolist()),
                    "None" if g_triple is None else str(g_triple.tolist()),
                )
                total = torch.zeros(2)
                if g_double is not None:
                    total = total + 2 * g_double
                if g_triple is not None:
                    total = total + 3 * g_triple
                return total

        return Split

    for flag in (True, False):
        double, _triple = two_outputs(flag).apply(torch.ones(2, requires_grad=True))
        double.sum().backward()

    class Double(Function):
        @staticmethod
        def forward(ctx, x):
            # The engine casts the incoming gradient to this dtype before
            # calling backward, e.g. to run an expensive backward in float32.
            ctx.set_output_grad_dtype(torch.float32)
            return x * 2

        @staticmethod
        def backward(ctx, grad_output):
            seen["dtype"] = str(grad_output.dtype)
            return grad_output * 2

    x64 = torch.ones(2, dtype=torch.float64, requires_grad=True)
    (grad64,) = torch.autograd.grad(Double.apply(x64).sum(), x64)
    return {
        "Sort: values.requires_grad, index.requires_grad": (
            values.requires_grad,
            index.requires_grad,
        ),
        "Sort: gradient routed back through the permutation": x.grad,
        "grads seen by backward, materialize_grads=True": seen[True],
        "grads seen by backward, materialize_grads=False": seen[False],
        "set_output_grad_dtype(float32): backward received": seen["dtype"],
        "... while the input and its gradient are": str(grad64.dtype),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(output_marks())
