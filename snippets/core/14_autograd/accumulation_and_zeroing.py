"""Gradients accumulate until they are cleared

From torch-tour core/14, Autograd mechanics and the graph. Runs on its own; needs torch.

Generated from src/torch_tour/core/t14_autograd.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def accumulation_and_zeroing(repeats: int = 3, set_to_none: bool = True) -> dict[str, Any]:
    """Call backward several times, then clear with `zero_grad(set_to_none=...)`.

    backward adds to `.grad` instead of replacing it. That is what makes
    gradient accumulation over several small batches work, and it is also the
    classic bug when the `zero_grad` call is forgotten.
    """
    model = nn.Linear(2, 1)
    x = torch.ones(1, 2)
    history = []
    for _ in range(repeats):
        model(x).sum().backward()
        history.append(model.weight.grad.flatten().tolist())
    grad_object = model.weight.grad
    model(x).sum().backward()
    # From the second pass on the engine adds in place: same tensor object.
    in_place = model.weight.grad is grad_object

    model.zero_grad(set_to_none=set_to_none)
    after_module = model.weight.grad
    # set_to_none=True (the default) drops the tensor instead of filling it with
    # zeros: no memset, and an optimizer skips a parameter whose grad is None,
    # while a zero gradient still triggers weight decay and momentum updates.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=0.1)
    before = model.weight.detach().clone()
    optimizer.step()
    moved = not torch.equal(before, model.weight)

    model(x).sum().backward()
    optimizer.zero_grad(set_to_none=set_to_none)
    return {
        "weight.grad after each backward": history,
        "later passes add into the same grad tensor": in_place,
        f"model.zero_grad(set_to_none={set_to_none}) leaves weight.grad": (
            None if after_module is None else after_module.flatten().tolist()
        ),
        "optimizer.step() right after that still moves the weights": moved,
        f"optimizer.zero_grad(set_to_none={set_to_none}) leaves weight.grad": (
            None if model.weight.grad is None else model.weight.grad.flatten().tolist()
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(accumulation_and_zeroing())
