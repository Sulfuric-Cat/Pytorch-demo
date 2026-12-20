"""Why gradcheck needs float64

From torch-tour core/15, Custom Function and gradient checking. Runs on its own; needs torch.

Generated from src/torch_tour/core/t15_custom_function.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from typing import Any

import torch
from torch.autograd import Function
from torch.autograd.gradcheck import gradcheck


def gradcheck_precision(point: float = 1.5) -> dict[str, Any]:
    """The error of a central difference as a function of eps, in both precisions.

    A finite difference subtracts two nearly equal numbers. Shrinking eps
    reduces the truncation error (∝ eps²) but amplifies rounding error
    (∝ machine epsilon / eps). In float32 the two meet far above gradcheck's
    tolerance, so a correct backward fails the check.
    """
    exact = torch.exp(torch.tensor(point, dtype=torch.float64)).item()
    exponents = [k / 2 for k in range(-20, -1)]
    eps_values = [10.0**e for e in exponents]
    errors: dict[str, list[float]] = {}
    for dtype in (torch.float32, torch.float64):
        x = torch.tensor(point, dtype=dtype)
        row = []
        for eps in eps_values:
            estimate = (torch.exp(x + eps) - torch.exp(x - eps)) / (2 * eps)
            # The floor keeps an exactly right estimate drawable on a log axis.
            row.append(max(abs(estimate.item() - exact) / exact, 1e-17))
        errors[str(dtype).removeprefix("torch.")] = row

    class Exp(Function):
        @staticmethod
        def forward(ctx, x):
            y = x.exp()
            ctx.save_for_backward(y)
            return y

        @staticmethod
        def backward(ctx, grad_output):
            (y,) = ctx.saved_tensors
            return grad_output * y

    x32 = torch.tensor([point], dtype=torch.float32, requires_grad=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        single = gradcheck(Exp.apply, (x32,), raise_exception=False)
    return {
        "eps": eps_values,
        "relative error": errors,
        # gradcheck accepts |numerical - analytical| <= atol + rtol * |numerical|.
        "gradcheck defaults": {"eps": 1e-6, "atol": 1e-5, "rtol": 1e-3},
        "gradcheck(correct Exp, float32 input)": single,
        "its warning": str(caught[0].message).strip() if caught else "none",
        "gradcheck(correct Exp, float64 input)": gradcheck(
            Exp.apply, (x32.detach().double().requires_grad_(),)
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(gradcheck_precision())
