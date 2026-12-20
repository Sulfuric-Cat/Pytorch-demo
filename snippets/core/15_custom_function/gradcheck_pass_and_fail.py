"""gradcheck: a correct backward passes, a wrong one is caught

From torch-tour core/15, Custom Function and gradient checking. Runs on its own; needs torch.

Generated from src/torch_tour/core/t15_custom_function.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.autograd import Function
from torch.autograd.gradcheck import GradcheckError, gradcheck, gradgradcheck


def gradcheck_pass_and_fail(wrong_factor: float = 2.0, n: int = 3) -> dict[str, Any]:
    """Compare a hand-written backward with finite differences.

    gradcheck perturbs each input by ±eps, builds the numerical Jacobian from
    the change in the output, and compares it with the Jacobian assembled from
    backward. The function is y = x³ (elementwise); the wrong version returns
    `wrong_factor`·x² instead of 3x².
    """

    def cube(factor: float) -> type[Function]:
        class Cube(Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x**3

            @staticmethod
            def backward(ctx, grad_output):
                (x,) = ctx.saved_tensors
                return grad_output * factor * x**2

        return Cube

    right, wrong = cube(3.0), cube(wrong_factor)
    x = torch.linspace(0.5, 1.5, n, dtype=torch.float64, requires_grad=True)

    try:
        gradcheck(wrong.apply, (x,))
        message = "no error"
    except GradcheckError as err:
        # A subclass of RuntimeError whose text carries both Jacobians.
        message = f"GradcheckError: {err}"

    # The same two matrices, rebuilt here so that they can be drawn.
    eps = 1e-6
    base = x.detach()
    numerical = torch.stack(
        [
            (wrong.apply(base + eps * e) - wrong.apply(base - eps * e)) / (2 * eps)
            for e in torch.eye(n, dtype=torch.float64)
        ],
        dim=1,
    )
    analytical = torch.autograd.functional.jacobian(wrong.apply, base)
    return {
        "gradcheck(correct)": gradcheck(right.apply, (x,)),
        # fast_mode checks a random projection instead of every column: far
        # fewer function evaluations for functions with many inputs.
        "gradcheck(correct, fast_mode=True)": gradcheck(right.apply, (x,), fast_mode=True),
        "gradgradcheck(correct)": gradgradcheck(right.apply, (x,)),
        "gradcheck(wrong, raise_exception=False)": gradcheck(
            wrong.apply, (x,), raise_exception=False
        ),
        "gradcheck(wrong)": message,
        "GradcheckError is a RuntimeError": issubclass(GradcheckError, RuntimeError),
        "numerical": numerical,
        "analytical": analytical,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(gradcheck_pass_and_fail())
