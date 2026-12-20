"""swap_in_optimizer_params_and_state

From torch-tour core/26, Optimizers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t26_optimizers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
from torch import nn


def swap_in_state() -> dict[str, Any]:
    """Run an optimizer step on other tensors than the ones it was built with.

    The context manager temporarily replaces both the parameters and the state.
    `load_state_dict` could only replace the state. Inside, `step()` acts on the
    tensors you supplied; on exit the live optimizer is as it was. The docs use
    this to trace a step with fake tensors; here a what-if step is taken on a
    copy of the model.
    """
    torch.manual_seed(0)
    model = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    # The optimizer's state must exist before it can be swapped, so take one real step.
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    live_before = {name: p.detach().clone() for name, p in model.named_parameters()}

    # Stand-ins in named_parameters() order, with their own gradients and a
    # copy of the state in state_dict() layout.
    shadow = {name: nn.Parameter(torch.full_like(p, 5.0)) for name, p in model.named_parameters()}
    for p in shadow.values():
        p.grad = torch.ones_like(p)
    shadow_state = copy.deepcopy(optimizer.state_dict())

    with torch.optim.swap_in_optimizer_params_and_state(optimizer, shadow, shadow_state):
        sees_shadow = optimizer.param_groups[0]["params"][0] is shadow["weight"]
        optimizer.step()

    live_state = optimizer.state_dict()["state"][0]["momentum_buffer"]
    return {
        "inside: optimizer holds the swapped-in tensor": sees_shadow,
        # 5 - lr * (0.9 * 1 + 1): old momentum 1, new gradient 1.
        "shadow weight after the step": shadow["weight"].detach(),
        # In-place edits of the state reach the dict that was passed in.
        "shadow momentum buffer": shadow_state["state"][0]["momentum_buffer"],
        "live parameters unchanged": all(
            torch.equal(live_before[name], p) for name, p in model.named_parameters()
        ),
        "live momentum buffer unchanged": live_state,
        "after: optimizer holds the model's weight again": optimizer.param_groups[0]["params"][0]
        is model.weight,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(swap_in_state())
