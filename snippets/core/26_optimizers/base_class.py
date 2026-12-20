"""The Optimizer base class

From torch-tour core/26, Optimizers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t26_optimizers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
from torch import nn


def base_class() -> dict[str, Any]:
    """param_groups, add_param_group, state, state_dict / load_state_dict and zero_grad."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    optimizer = torch.optim.SGD(model[0].parameters(), lr=0.1, momentum=0.9)
    out: dict[str, Any] = {"type is an Optimizer": isinstance(optimizer, torch.optim.Optimizer)}

    # A group is a dict: its parameters plus every hyperparameter. Options that
    # a group does not set are filled from `optimizer.defaults`.
    optimizer.add_param_group({"params": model[2].parameters(), "lr": 0.01})
    out["param_groups"] = [
        {k: (len(v) if k == "params" else v) for k, v in group.items() if k in ("params", "lr")}
        for group in optimizer.param_groups
    ]
    out["defaults"] = {k: optimizer.defaults[k] for k in ("lr", "momentum", "weight_decay")}

    # State (here: momentum buffers) is created lazily by the first step.
    out["state entries before the first step"] = len(optimizer.state)
    model(torch.randn(16, 4)).square().mean().backward()
    optimizer.step()
    out["state entries after the first step"] = len(optimizer.state)
    out["state keys of one parameter"] = list(optimizer.state[model[0].weight])

    # zero_grad() sets .grad to None by default: nothing to zero next time, and
    # a parameter that got no gradient is skipped instead of "updated" by zero
    # (which matters with momentum and weight decay).
    optimizer.zero_grad()
    out["grad after zero_grad()"] = model[0].weight.grad
    model(torch.randn(16, 4)).square().mean().backward()
    optimizer.zero_grad(set_to_none=False)
    out["grad after zero_grad(set_to_none=False)"] = float(model[0].weight.grad.abs().sum())

    # state_dict refers to parameters by position (0, 1, 2, ...), not by tensor,
    # so it can be loaded into an optimizer built over a fresh copy of the model
    # as long as the parameters are passed in the same order.
    saved = optimizer.state_dict()
    out["state_dict keys"] = list(saved)
    out["state_dict param ids"] = [group["params"] for group in saved["param_groups"]]

    clone = copy.deepcopy(model)
    fresh = torch.optim.SGD(
        [{"params": clone[0].parameters()}, {"params": clone[2].parameters()}], lr=1.0
    )
    fresh.load_state_dict(saved)
    # Hyperparameters come back with the state: the lr=1.0 above is overwritten.
    out["lrs after load_state_dict"] = [group["lr"] for group in fresh.param_groups]
    out["momentum buffer restored"] = bool(
        torch.equal(
            fresh.state[clone[0].weight]["momentum_buffer"],
            optimizer.state[model[0].weight]["momentum_buffer"],
        )
    )

    # Changing a hyperparameter by hand is just writing into the group dict;
    # this is all a learning-rate scheduler does (core/27).
    for group in optimizer.param_groups:
        group["lr"] *= 0.5
    out["lrs after halving by hand"] = [group["lr"] for group in optimizer.param_groups]
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(base_class())
