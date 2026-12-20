"""Forward or reverse? Count the passes for a full Jacobian

From torch-tour core/16, Forward-mode AD and the functional API. Runs on its own; needs torch.

Generated from src/torch_tour/core/t16_forward_ad.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from typing import Any

import torch
import torch.autograd.forward_ad as fwAD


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


def mode_cost(inputs: int = 6, outputs: int = 3) -> dict[str, Any]:
    """Build the Jacobian of f: R^inputs -> R^outputs both ways and count passes.

    Forward mode yields one column per pass (one per input), reverse mode one
    row per pass (one per output). A loss has one output, which is why training
    uses reverse mode; a function with few inputs and many outputs is the
    opposite case.
    """
    _load_forward_ad()

    def measure(n_in: int, n_out: int) -> dict[str, Any]:
        g = torch.Generator().manual_seed(n_in * 100 + n_out)
        w = torch.randn(n_out, n_in, generator=g)
        x = torch.randn(n_in, generator=g)

        def f(inp: torch.Tensor) -> torch.Tensor:
            return torch.tanh(w @ inp)

        columns = []
        with fwAD.dual_level():
            for basis in torch.eye(n_in):
                # One dual forward pass per input direction.
                columns.append(fwAD.unpack_dual(f(fwAD.make_dual(x, basis))).tangent)
        by_forward = torch.stack(columns, dim=1)

        leaf = x.clone().requires_grad_()
        y = f(leaf)
        rows = []
        for basis in torch.eye(n_out):
            # One backward pass per output; the graph is kept for the next one.
            rows.append(torch.autograd.grad(y, leaf, grad_outputs=basis, retain_graph=True)[0])
        by_reverse = torch.stack(rows)
        return {
            "inputs": n_in,
            "outputs": n_out,
            "forward passes": len(columns),
            "reverse passes": len(rows),
            "same Jacobian": bool(torch.allclose(by_forward, by_reverse, atol=1e-6)),
            "jacobian": by_forward,
        }

    chosen = measure(inputs, outputs)
    sweep = [measure(n_in, n_out) for n_in, n_out in ((1, 32), (4, 16), (8, 8), (16, 4), (32, 1))]
    for row in sweep:
        del row["jacobian"]
    return {
        "jacobian": chosen.pop("jacobian"),
        "chosen": chosen,
        "cheaper mode": (
            "forward" if inputs < outputs else "reverse" if outputs < inputs else "either"
        ),
        "sweep": sweep,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(mode_cost())
