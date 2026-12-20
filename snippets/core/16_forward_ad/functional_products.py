"""vjp, jvp, hvp, vhp: products without the matrix

From torch-tour core/16, Forward-mode AD and the functional API. Runs on its own; needs torch.

Generated from src/torch_tour/core/t16_forward_ad.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.autograd import functional as AF


def _wave(x: torch.Tensor) -> torch.Tensor:
    """R³ -> R², the small example function of this topic."""
    return torch.stack([x[0] * x[1], x[1].sin() * x[2]])


def _coupled(x: torch.Tensor) -> torch.Tensor:
    """R^n -> R with a Hessian that has a diagonal and neighbour terms."""
    return (x**3).sum() + (x[:-1] * x[1:]).sum()


def functional_products() -> list[dict[str, Any]]:
    """The four product helpers against the explicit Jacobian and Hessian.

    Each returns `(f(x), product)`. They exist because the product costs about
    one extra pass, while the matrix costs one pass per row or column.
    """
    x = torch.tensor([1.0, 2.0, 3.0])
    v_in = torch.tensor([1.0, -1.0, 0.5])
    v_out = torch.tensor([2.0, -1.0])
    jacobian = AF.jacobian(_wave, x)
    hessian = AF.hessian(_coupled, x)

    def row(name: str, result: torch.Tensor, expected: torch.Tensor, how: str) -> dict[str, Any]:
        return {
            "call": name,
            "result": str([round(float(r), 4) for r in result]),
            "equals": how,
            "matches": bool(torch.allclose(result, expected, atol=1e-5)),
        }

    return [
        # One backward pass.
        row("vjp(f, x, v)", AF.vjp(_wave, x, v_out)[1], v_out @ jacobian, "vᵀ·J"),
        # Not forward mode: this helper uses two backward passes (the "double
        # backward trick"); its docs recommend torch.func.jvp or forward_ad.
        row("jvp(f, x, v)", AF.jvp(_wave, x, v_in)[1], jacobian @ v_in, "J·v"),
        # vhp is one double backward. hvp needs the double backward trick on
        # top of that and its docs call it "significantly slower than vhp": for
        # a symmetric Hessian the two are equal, so prefer vhp.
        row("hvp(g, x, v)", AF.hvp(_coupled, x, v_in)[1], hessian @ v_in, "H·v"),
        row("vhp(g, x, v)", AF.vhp(_coupled, x, v_in)[1], v_in @ hessian, "vᵀ·H"),
    ]


if __name__ == "__main__":
    from pprint import pprint

    pprint(functional_products())
