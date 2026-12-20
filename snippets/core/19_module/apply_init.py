"""apply: run a function on every submodule

From torch-tour core/19, Module anatomy, containers and hooks. Runs on its own; needs torch.

Generated from src/torch_tour/core/t19_module.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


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


def apply_init(seed: int = 0) -> dict[str, Any]:
    """Custom initialization with `Module.apply`, which visits children before parents."""
    torch.manual_seed(seed)
    model = Net()
    visited: list[str] = []

    def init(module: nn.Module) -> None:
        visited.append(type(module).__name__)
        # Dispatch on the layer type: each kind of layer wants its own scheme.
        if isinstance(module, nn.Linear):
            nn.init.constant_(module.weight, 0.5)
            nn.init.zeros_(module.bias)

    returned = model.apply(init)
    return {
        "visit order (children first, root last)": visited,
        "apply returns the module": returned is model,
        "all Linear weights are 0.5": all(
            bool((m.weight == 0.5).all()) for m in model.modules() if isinstance(m, nn.Linear)
        ),
        "BatchNorm weight untouched": bool((model.norm.weight == 1).all()),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(apply_init())
