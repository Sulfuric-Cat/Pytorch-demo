"""Options of grad: retain_graph, allow_unused, grad_outputs, is_grads_batched

From torch-tour core/14, Autograd mechanics and the graph. Runs on its own; needs torch.

Generated from src/torch_tour/core/t14_autograd.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch


def _error(fn: Callable[[], Any]) -> str:
    """Call `fn` and return the error it raises as text, exactly as torch words it."""
    try:
        fn()
    except Exception as err:
        return f"{type(err).__name__}: {err}"
    return "no error"


def grad_options(n: int = 4) -> dict[str, Any]:
    """The keyword arguments of `torch.autograd.grad`, each with the error it prevents.

    The function is y_i = x_i · x_(i-1) (indices wrap), so its Jacobian has two
    non-zero bands and is easy to recognise in the heatmap.
    """
    x = torch.arange(1.0, n + 1, requires_grad=True)
    unused = torch.tensor(1.0, requires_grad=True)

    def f() -> torch.Tensor:
        return x * x.roll(1)

    errors = {}
    y = f().sum()
    torch.autograd.grad(y, x)
    # The first pass freed the saved tensors to release memory early.
    errors["second grad() on the same graph"] = _error(lambda: torch.autograd.grad(y, x))
    y = f().sum()
    torch.autograd.grad(y, x, retain_graph=True)
    second = torch.autograd.grad(y, x)[0]

    errors["input that the output does not depend on"] = _error(
        lambda: torch.autograd.grad(f().sum(), [x, unused])
    )
    # A vector output has no single gradient: autograd computes vᵀ·J and needs v.
    errors["non-scalar output without grad_outputs"] = _error(lambda: torch.autograd.grad(f(), x))

    v = torch.zeros(n)
    v[0] = 1.0
    # One backward pass gives one row combination vᵀ·J. With a one-hot v: row 0.
    row0 = torch.autograd.grad(f(), x, grad_outputs=v)[0]
    # is_grads_batched runs the backward pass under vmap: every row of the
    # identity is one v, so the whole Jacobian comes out of a single call.
    jacobian = torch.autograd.grad(f(), x, grad_outputs=torch.eye(n), is_grads_batched=True)[0]
    return {
        "errors": errors,
        "after retain_graph=True the second call works": second,
        "allow_unused=True": torch.autograd.grad(f().sum(), [x, unused], allow_unused=True)[1],
        # materialize_grads turns that None into zeros, which saves an `if` later.
        "allow_unused=True, materialize_grads=True": torch.autograd.grad(
            f().sum(), [x, unused], allow_unused=True, materialize_grads=True
        )[1],
        "grad_outputs = one-hot(0) gives Jacobian row 0": row0,
        "jacobian": jacobian,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(grad_options())
