"""train, eval, requires_grad_ and zero_grad

From torch-tour core/19, Module anatomy, containers and hooks. Runs on its own; needs torch.

Generated from src/torch_tour/core/t19_module.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def modes_and_grad(p_drop: float = 0.5, seed: int = 0) -> dict[str, Any]:
    """The switches a training loop flips, and what each one really changes.

    `eval()` and `no_grad()` are independent: the first changes layer behaviour
    (dropout, batch norm), the second stops gradient tracking. Validation code
    needs both, and forgetting `train()` afterwards is a classic silent bug.
    """
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(4, 4), nn.Dropout(p_drop), nn.Linear(4, 1))
    x = torch.ones(1, 4)
    out: dict[str, Any] = {"training flag after construction": model.training}
    # Two calls in training mode differ, because dropout draws a new mask each time.
    out["train(): two calls give the same output"] = bool(torch.equal(model(x), model(x)))
    model.eval()
    # eval() is train(False); it sets the flag on every submodule.
    out["after eval(): flags"] = [m.training for m in model.modules()]
    out["eval(): two calls give the same output"] = bool(torch.equal(model(x), model(x)))
    # eval() does not stop autograd: the output still carries a graph.
    out["eval(): output.requires_grad"] = model(x).requires_grad
    model.train()

    # Freezing: requires_grad_(False) on a submodule removes it from training.
    model[0].requires_grad_(False)
    out["requires_grad per parameter"] = {n: p.requires_grad for n, p in model.named_parameters()}
    model(x).sum().backward()
    out["grad is None for frozen layer"] = model[0].weight.grad is None
    out["grad exists for trained layer"] = model[2].weight.grad is not None
    # zero_grad sets gradients to None by default (set_to_none=True), which frees
    # the memory and lets optimizers skip parameters that got no gradient.
    model.zero_grad()
    out["after zero_grad(): grad"] = model[2].weight.grad
    model(x).sum().backward()
    model.zero_grad(set_to_none=False)
    out["after zero_grad(set_to_none=False): grad sum"] = float(model[2].weight.grad.sum())
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(modes_and_grad())
