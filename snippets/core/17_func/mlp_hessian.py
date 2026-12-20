"""The Hessian of a small MLP

From torch-tour core/17, torch.func transforms. Runs on its own; needs torch.

Generated from src/torch_tour/core/t17_func.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from typing import Any

import torch
import torch.autograd.forward_ad as fwAD
from torch import nn
from torch.func import functional_call, hessian, jacfwd, jacrev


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


def mlp_hessian(hidden: int = 3, seed: int = 0) -> dict[str, Any]:
    """Second derivatives of a loss with respect to every parameter of a network.

    `hessian(f)` is `jacfwd(jacrev(f))`. Given a dict of parameters it returns a
    dict of dicts of blocks; here the blocks are assembled into one matrix so
    the structure between layers can be seen.
    """
    _load_forward_ad()
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(2, hidden), nn.Tanh(), nn.Linear(hidden, 1))
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(16, 2, generator=g)
    y = torch.randn(16, 1, generator=g)
    params = {name: p.detach() for name, p in model.named_parameters()}

    def loss(p: dict[str, torch.Tensor]) -> torch.Tensor:
        return (functional_call(model, p, (x,)) - y).pow(2).mean()

    blocks = hessian(loss)(params)
    sizes = {name: p.numel() for name, p in params.items()}
    # blocks[a][b] has shape (*shape_a, *shape_b): flatten each to 2-D and tile.
    full = torch.cat(
        [
            torch.cat([blocks[a][b].reshape(sizes[a], sizes[b]) for b in params], dim=1)
            for a in params
        ]
    )
    composed = jacfwd(jacrev(loss))(params)
    last = list(params)[-1]
    return {
        "hessian": full,
        "parameter blocks (name: count)": sizes,
        "symmetric": bool(torch.allclose(full, full.T, atol=1e-6)),
        "hessian == jacfwd(jacrev(loss))": bool(
            torch.allclose(blocks[last][last], composed[last][last], atol=1e-6)
        ),
        # The output layer is linear, so the loss is quadratic in its bias:
        # d²/db² mean((.. + b - y)²) = 2 exactly.
        "d²loss / d(output bias)²": float(blocks[last][last].squeeze()),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(mlp_hessian())
