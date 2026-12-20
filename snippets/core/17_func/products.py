"""vjp, jvp and linearize

From torch-tour core/17, torch.func transforms. Runs on its own; needs torch.

Generated from src/torch_tour/core/t17_func.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from typing import Any

import torch
import torch.autograd.forward_ad as fwAD
from torch.func import jacrev, jvp, linearize, vjp


def _load_forward_ad() -> None:
    """Make torch load its forward-mode decompositions now, quietly.

    jvp, jacfwd and hessian use forward-mode AD. Its first use in a process
    triggers a lazy import through a deprecated internal path that prints a
    FutureWarning about torch.jit.script, unrelated to the code shown here.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        with fwAD.dual_level():
            fwAD.make_dual(torch.zeros(1), torch.zeros(1))


def _wave(x: torch.Tensor) -> torch.Tensor:
    """R³ -> R², the same small function core/16 uses."""
    return torch.stack([x[0] * x[1], x[1].sin() * x[2]])


def products() -> dict[str, Any]:
    """Reverse- and forward-mode products as functions, for f(x) = [x0·x1, sin(x1)·x2].

    `vjp` returns a function that maps a vector in output space back to input
    space (one backward pass per call); `jvp` pushes one input direction
    forward. `linearize` is the choice when many directions go through the same
    point: it records the linear map once.
    """
    _load_forward_ad()
    x = torch.tensor([1.0, 2.0, 3.0])
    jacobian = jacrev(_wave)(x)
    u = torch.tensor([1.0, -1.0])
    v = torch.tensor([1.0, 0.0, 2.0])

    output, vjp_fn = vjp(_wave, x)
    _, tangent = jvp(_wave, (x,), (v,))
    with warnings.catch_warnings():
        # linearize traces the function with torch.fx; its constant folding
        # emits an internal UserWarning that says nothing about our code.
        warnings.simplefilter("ignore", UserWarning)
        _, jvp_fn = linearize(_wave, x)
        # The traced linear map is reused: no second evaluation of sin, cos, ...
        columns = torch.stack([jvp_fn(e) for e in torch.eye(3)], dim=1)
    return {
        "f(x)": output,
        "vjp_fn(u) = uᵀ·J": vjp_fn(u)[0],
        "u @ jacobian": u @ jacobian,
        "jvp(f, (x,), (v,)) = J·v": tangent,
        "jacobian @ v": jacobian @ v,
        "linearize: jvp_fn applied to each basis vector": columns,
        "... equals the Jacobian": bool(torch.allclose(columns, jacobian)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(products())
