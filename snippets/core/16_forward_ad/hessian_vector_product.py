"""Hessian-vector products: forward over reverse

From torch-tour core/16, Forward-mode AD and the functional API. Runs on its own; needs torch.

Generated from src/torch_tour/core/t16_forward_ad.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from typing import Any

import torch
import torch.autograd.forward_ad as fwAD
from torch.autograd import functional as AF


def _load_forward_ad() -> None:
    """Make torch load its forward-mode decompositions now, quietly.

    The first dual tensor of a process triggers a lazy import that goes through
    a deprecated internal path and prints a FutureWarning about torch.jit.script.
    It has nothing to do with the code in these demos, so it is absorbed here.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        with fwAD.dual_level():
            fwAD.make_dual(torch.zeros(1), torch.zeros(1))


def _coupled(x: torch.Tensor) -> torch.Tensor:
    """R^n -> R with a Hessian that has a diagonal and neighbour terms."""
    return (x**3).sum() + (x[:-1] * x[1:]).sum()


def hessian_vector_product(n: int = 5, seed: int = 0) -> dict[str, Any]:
    """H·v without ever building H, by pushing a tangent through a gradient.

    The gradient is itself a function R^n -> R^n, and H·v is its directional
    derivative. Reverse mode computes the gradient; running that computation on
    dual tensors gives the derivative of the gradient along v in the same pass.
    """
    _load_forward_ad()
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, generator=g, dtype=torch.float64)
    v = torch.randn(n, generator=g, dtype=torch.float64)

    with fwAD.dual_level():
        dual = fwAD.make_dual(x.clone().requires_grad_(), v)
        (grad,) = torch.autograd.grad(_coupled(dual), dual)
        # The backward pass ran on dual tensors, so the gradient has a tangent.
        forward_over_reverse = fwAD.unpack_dual(grad).tangent

    # The classic alternative: differentiate (gradient · v) a second time.
    # It has to keep the graph of the first backward pass in memory.
    leaf = x.clone().requires_grad_()
    (grad,) = torch.autograd.grad(_coupled(leaf), leaf, create_graph=True)
    (reverse_over_reverse,) = torch.autograd.grad(grad @ v, leaf)

    hessian = AF.hessian(_coupled, x)
    return {
        "forward over reverse": forward_over_reverse,
        "reverse over reverse (double backward)": reverse_over_reverse,
        "full Hessian @ v (n times the work)": hessian @ v,
        "max difference between the three": float(
            max(
                (forward_over_reverse - hessian @ v).abs().max(),
                (reverse_over_reverse - hessian @ v).abs().max(),
            )
        ),
        "hessian": hessian,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(hessian_vector_product())
