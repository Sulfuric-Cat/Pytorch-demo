"""A JVP in one forward pass, checked three ways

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


def jvp_one_pass(width: int = 6, seed: int = 0) -> dict[str, Any]:
    """Directional derivative of a small network along a random direction.

    Forward mode is compared with a central finite difference (the definition)
    and with J·v assembled from the full reverse-mode Jacobian (`width` backward
    passes for the same information).
    """
    _load_forward_ad()
    g = torch.Generator().manual_seed(seed)
    w1 = torch.randn(16, 4, generator=g, dtype=torch.float64)
    w2 = torch.randn(width, 16, generator=g, dtype=torch.float64) / 4
    x = torch.randn(4, generator=g, dtype=torch.float64)
    v = torch.randn(4, generator=g, dtype=torch.float64)

    def net(inp: torch.Tensor) -> torch.Tensor:
        return w2 @ torch.tanh(w1 @ inp)

    with fwAD.dual_level():
        forward = fwAD.unpack_dual(net(fwAD.make_dual(x, v))).tangent
    # float64 on purpose: in float32 the finite difference would be the
    # least accurate of the three (see core/15, "Why gradcheck needs float64").
    h = 1e-6
    finite = (net(x + h * v) - net(x - h * v)) / (2 * h)
    reverse = AF.jacobian(net, x) @ v
    return {
        "forward mode (1 pass)": forward,
        "finite difference (2 evaluations, approximate)": finite,
        f"reverse-mode Jacobian @ v ({width} backward passes)": reverse,
        "max |forward - reverse|": float((forward - reverse).abs().max()),
        "max |forward - finite difference|": float((forward - finite).abs().max()),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(jvp_one_pass())
