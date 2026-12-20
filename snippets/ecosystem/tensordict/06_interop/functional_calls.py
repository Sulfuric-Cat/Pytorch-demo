"""Parameters as a TensorDict: from_module and to_module

From torch-tour tensordict/06, Functional calls, vmap, compile and sharing between processes. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t06_interop.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import torch
from torch import nn


def _mlp(hidden: int = 8) -> nn.Module:
    return nn.Sequential(nn.Linear(2, hidden), nn.Tanh(), nn.Linear(hidden, 1))


def functional_calls(seed: int = 0) -> dict[str, Any]:
    """from_module reads a module's parameters into a TensorDict; to_module puts others in.

    Used as a context manager, to_module swaps the weights for the block and
    restores them afterwards: one network object can run with any number of
    weight sets (a target network, an ensemble member, a perturbed copy).
    Because the parameters are one TensorDict, torch.func.grad can return
    gradients with the same structure.
    """
    torch.manual_seed(seed)
    net = _mlp()
    x, y = torch.randn(16, 2), torch.randn(16, 1)
    params = tensordict.TensorDict.from_module(net)
    zeros = params.apply(torch.zeros_like)
    with torch.no_grad():
        with zeros.to_module(net):
            inside = float(net(x).abs().sum())
        after = float(net(x).abs().sum())

    def loss(p: Any) -> torch.Tensor:
        with p.to_module(net):
            return ((net(x) - y) ** 2).mean()

    # detach(): torch.func.grad differentiates with respect to its input and
    # must not also see the parameters' own autograd history.
    grads = torch.func.grad(loss)(params.detach())
    loss(params).backward()
    # return_swap=True returns the weights that were in the module, so the
    # swap can be undone later by calling to_module with them.
    old = zeros.to_module(net, return_swap=True)
    with torch.no_grad():
        swapped = float(net(x).abs().sum())
        old.to_module(net)
        restored = round(float(net(x).abs().sum()), 4)
    return {
        "from_module(net)": repr(params),
        "output with zero weights (inside the with block)": inside,
        "output after the block (weights restored)": round(after, 4),
        "torch.func.grad(loss)(params) type": type(grads).__name__,
        "grad keys": [".".join(k) for k in grads.keys(True, True)],
        # The keys of the gradient TensorDict are the parameter names, split at dots.
        "func.grad equals autograd .grad": all(
            torch.allclose(grads[tuple(name.split("."))], p.grad)
            for name, p in net.named_parameters()
        ),
        "output after to_module(return_swap=True)": swapped,
        "output after putting the old weights back": restored,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(functional_calls())
