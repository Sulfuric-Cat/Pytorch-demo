"""Per-parameter options: no weight decay on biases and norms

From torch-tour core/26, Optimizers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t26_optimizers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def per_parameter_options(
    lr: float = 0.1, head_lr: float = 0.01, weight_decay: float = 0.5, steps: int = 10
) -> list[dict[str, Any]]:
    """Give groups of parameters their own learning rate and weight decay.

    Decaying biases and normalisation weights pulls them towards zero for no
    benefit (a LayerNorm weight wants to stay near 1), so the usual recipe
    decays matrices only. The gradients are set to zero here so that the only
    thing moving a parameter is its decay: the shrink factor can be checked
    exactly.
    """
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.LayerNorm(8), nn.Linear(8, 2))
    with torch.no_grad():
        for p in model.parameters():
            # Biases start at zero; random values give every parameter a norm to follow.
            p.normal_()
    head = model[2]
    # ndim >= 2 selects weight matrices (and conv kernels); biases and norm
    # parameters are 1-D.
    decay = [p for p in model[:2].parameters() if p.ndim >= 2]
    no_decay = [p for p in model[:2].parameters() if p.ndim < 2]
    optimizer = torch.optim.SGD(
        [
            {"params": decay},
            {"params": no_decay, "weight_decay": 0.0},
            # The head gets its own, smaller learning rate (as when fine-tuning).
            {"params": head.weight, "lr": head_lr},
            {"params": head.bias, "lr": head_lr, "weight_decay": 0.0},
        ],
        # Keyword arguments are the defaults for groups that do not override them.
        lr=lr,
        weight_decay=weight_decay,
    )
    names = {id(p): name for name, p in model.named_parameters()}
    before = {name: float(p.detach().norm()) for name, p in model.named_parameters()}
    for _ in range(steps):
        for p in model.parameters():
            p.grad = torch.zeros_like(p)
        optimizer.step()

    rows = []
    for index, group in enumerate(optimizer.param_groups):
        for p in group["params"]:
            name = names[id(p)]
            rows.append(
                {
                    "parameter": name,
                    "group": index,
                    "lr": group["lr"],
                    "weight_decay": group["weight_decay"],
                    "norm after / before": float(p.detach().norm()) / before[name],
                    # SGD adds weight_decay * p to the gradient, so with a zero
                    # gradient each step multiplies p by (1 - lr * weight_decay).
                    "expected (1 - lr*wd)^steps": (1 - group["lr"] * group["weight_decay"])
                    ** steps,
                }
            )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(per_parameter_options())
