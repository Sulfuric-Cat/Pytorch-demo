"""autograd.functional.hessian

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


def functional_hessian(n: int = 5, forward_over_reverse: bool = False) -> dict[str, Any]:
    """The Hessian of f(x) = Σ x_i³ + Σ x_i·x_(i+1): 6x on the diagonal, 1 beside it.

    `hessian` is the Jacobian of the gradient. `outer_jacobian_strategy` picks
    how that outer Jacobian is taken; forward mode over the reverse-mode
    gradient is usually the cheaper combination.
    """
    _load_forward_ad()
    x = torch.linspace(-1.0, 1.0, n)
    if forward_over_reverse:
        # As with jacobian, forward mode exists only on the vectorized path:
        # one batched forward pass over the gradient instead of n backward passes.
        hessian = AF.hessian(_coupled, x, vectorize=True, outer_jacobian_strategy="forward-mode")
    else:
        # The default differentiates the gradient with one more backward pass
        # per input, which needs the graph of the first pass kept in memory.
        hessian = AF.hessian(_coupled, x)
    expected = (
        torch.diag(6 * x) + torch.diag(torch.ones(n - 1), 1) + torch.diag(torch.ones(n - 1), -1)
    )
    return {
        "hessian": hessian.detach(),
        "matches 6·diag(x) + neighbours": bool(torch.allclose(hessian, expected, atol=1e-6)),
        "symmetric": bool(torch.allclose(hessian, hessian.T)),
        "strategy": "forward over reverse" if forward_over_reverse else "reverse over reverse",
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(functional_hessian())
