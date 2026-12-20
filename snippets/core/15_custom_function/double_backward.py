"""Double backward and once_differentiable

From torch-tour core/15, Custom Function and gradient checking. Runs on its own; needs torch.

Generated from src/torch_tour/core/t15_custom_function.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch.autograd import Function
from torch.autograd.function import once_differentiable
from torch.autograd.gradcheck import gradgradcheck


def _error(fn: Callable[[], Any]) -> str:
    """Call `fn` and return the error it raises as text, exactly as torch words it."""
    try:
        fn()
    except Exception as err:
        return f"{type(err).__name__}: {err}"
    return "no error"


def double_backward() -> dict[str, Any]:
    """Second derivatives of x³ through three versions of the same backward.

    A backward written with differentiable torch operations can itself be
    differentiated. One that leaves torch (NumPy, `.detach()`) cannot, and then
    gives a wrong second derivative without any error. `once_differentiable`
    turns that silent mistake into a loud one.
    """

    class Cube(Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            return x**3

        @staticmethod
        def backward(ctx, grad_output):
            (x,) = ctx.saved_tensors
            # Ordinary differentiable operations: with create_graph=True they
            # are recorded, and that record is the second derivative.
            return grad_output * 3 * x**2

    class CubeNumpy(Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            return x**3

        @staticmethod
        def backward(ctx, grad_output):
            (x,) = ctx.saved_tensors
            # The local derivative is computed outside autograd's view.
            return grad_output * torch.from_numpy(3 * x.detach().numpy() ** 2)

    class CubeOnce(Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            return x**3

        @staticmethod
        @once_differentiable
        def backward(ctx, grad_output):
            (x,) = ctx.saved_tensors
            return grad_output * torch.from_numpy(3 * x.detach().numpy() ** 2)

    x = torch.tensor([1.0, 2.0], dtype=torch.float64, requires_grad=True)

    def penalty_gradient(fn: type[Function]) -> torch.Tensor:
        # A gradient penalty: differentiate the squared norm of a gradient.
        y = (fn.apply(x) ** 2).sum()
        (g,) = torch.autograd.grad(y, x, create_graph=True)
        x.grad = None
        (g**2).sum().backward()
        return x.grad

    # y = x⁶, g = 6x⁵, d/dx of g² = 2·g·g' = 360·x⁹.
    exact = 360 * x.detach() ** 9
    return {
        "exact d/dx (dy/dx)²": exact,
        "differentiable backward": penalty_gradient(Cube),
        "backward through NumPy (no error, wrong)": penalty_gradient(CubeNumpy),
        "the same with @once_differentiable": _error(lambda: penalty_gradient(CubeOnce)),
        "gradgradcheck(Cube)": gradgradcheck(Cube.apply, (x,)),
        "gradgradcheck(CubeNumpy, raise_exception=False)": gradgradcheck(
            CubeNumpy.apply, (x,), raise_exception=False
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(double_backward())
