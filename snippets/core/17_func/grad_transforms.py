"""grad and grad_and_value: functions in, gradient functions out

From torch-tour core/17, torch.func transforms. Runs on its own; needs torch.

Generated from src/torch_tour/core/t17_func.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch.func import grad, grad_and_value


def _error(fn: Callable[[], Any]) -> str:
    """Call `fn` and return the error it raises as text, exactly as torch words it."""
    try:
        fn()
    except Exception as err:
        return f"{type(err).__name__}: {err}"
    return "no error"


def grad_transforms(point: float = 2.0) -> dict[str, Any]:
    """`torch.func.grad` compared with the `.backward()` way of thinking.

    No `requires_grad`, no `.grad` attribute, no graph to free: `grad(f)` is a
    new function. Because it is just a function, it can be transformed again.
    """
    x = torch.tensor([1.0, point, 3.0])

    def f(v: torch.Tensor) -> torch.Tensor:
        return (v**3).sum()

    def two_args(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (a * b).sum()

    def with_aux(v: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # has_aux=True: the first output is differentiated, the second is
        # passed through untouched. Handy for returning predictions or logs.
        return (v**2).sum(), {"largest": v.max()}

    gradient, value = grad_and_value(f)(x)
    aux_grad, aux = grad(with_aux, has_aux=True)(x)
    return {
        "grad(f)(x) = 3x²": grad(f)(x),
        # One forward pass for both, instead of calling f a second time.
        "grad_and_value(f)(x)": (gradient, value),
        "x.requires_grad afterwards": x.requires_grad,
        "argnums=(0, 1) differentiates both arguments": grad(two_args, argnums=(0, 1))(x, 2 * x),
        "has_aux=True returns (gradient, aux)": (aux_grad, aux),
        # Nesting transforms is how higher derivatives are written: d²/dt² t³ = 6t.
        "grad(grad(t³))(point)": grad(grad(lambda t: t**3))(torch.tensor(point)),
        "grad of a non-scalar function": _error(lambda: grad(lambda v: v * 2)(x)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(grad_transforms())
