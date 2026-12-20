"""ModuleTracker: which module is running right now?

From torch-tour core/19, Module anatomy, containers and hooks. Runs on its own; needs torch.

Generated from src/torch_tour/core/t19_module.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.utils.module_tracker import ModuleTracker


class Block(nn.Module):
    """Linear + activation, used to build nested models for the traversal demos."""

    def __init__(self, n_in: int, n_out: int) -> None:
        super().__init__()
        self.linear = nn.Linear(n_in, n_out)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.linear(x))


class Net(nn.Module):
    """A small nested model: two blocks, a normalization layer and a head."""

    def __init__(self, n_in: int = 4, hidden: int = 8, n_out: int = 2) -> None:
        super().__init__()
        self.body = nn.Sequential(Block(n_in, hidden), Block(hidden, hidden))
        self.norm = nn.BatchNorm1d(hidden)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(self.body(x)))


def module_tracker() -> dict[str, Any]:
    """Ask, from inside any function, which modules are currently executing.

    `ModuleTracker` installs global forward hooks plus autograd hooks, so the
    answer is available in the forward pass and again in the backward pass. It
    is the building block for tools that attribute cost to layers (the FLOP
    counter in `torch.utils.flop_counter` uses it).
    """
    model = Net()
    seen_forward: dict[str, list[str]] = {}
    seen_backward: list[list[str]] = []

    with ModuleTracker() as tracker:

        def probe(module: nn.Module, args: tuple) -> None:
            # tracker.parents holds the fully qualified names of every module
            # whose forward is on the call stack; "Global" is always present.
            seen_forward[type(module).__name__] = sorted(tracker.parents)

        def grad_probe(grad: torch.Tensor) -> None:
            seen_backward.append([*sorted(tracker.parents), f"is_bw={tracker.is_bw}"])

        # A pre-hook, so that the probe runs while the layer is still "open".
        handle = model.body[1].linear.register_forward_pre_hook(probe)
        out = model(torch.randn(4, 4, requires_grad=True))
        out.register_hook(grad_probe)
        in_forward = tracker.is_bw
        out.sum().backward()
        handle.remove()
    return {
        "parents while body.1.linear ran": seen_forward["Linear"],
        "is_bw during the forward pass": in_forward,
        "parents when the output's gradient arrived": seen_backward[0],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(module_tracker())
