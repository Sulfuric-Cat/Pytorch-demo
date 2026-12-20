"""Walking a module tree

From torch-tour core/19, Module anatomy, containers and hooks. Runs on its own; needs torch.

Generated from src/torch_tour/core/t19_module.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class Scaler(nn.Module):
    """A tiny layer that holds one of every kind of tensor a module can own."""

    def __init__(self, features: int = 3) -> None:
        super().__init__()
        # Learnable: assigning an nn.Parameter registers it automatically.
        self.weight = nn.Parameter(torch.ones(features))
        # The explicit spelling of the same thing; also the way to register "no bias".
        self.register_parameter("bias", nn.Parameter(torch.zeros(features)))
        # State that is saved and moved but not trained (like BatchNorm's running mean).
        self.register_buffer("running_mean", torch.zeros(features))
        # nn.Buffer is the attribute-style spelling of register_buffer. The wrapper
        # is only a marker: what ends up stored is a plain tensor.
        self.steps = nn.Buffer(torch.tensor(0))
        # Non-persistent: moved with the module, but left out of the state dict.
        # Right for caches that can be rebuilt, such as a positional table.
        self.register_buffer("cache", torch.arange(features).float(), persistent=False)
        # A plain tensor attribute: the module does not know it exists.
        self.forgotten = torch.full((features,), 7.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.running_mean) * self.weight + self.bias

    def extra_repr(self) -> str:
        # Shown inside the parentheses of repr(module); keep it to the constructor arguments.
        return f"features={self.weight.numel()}"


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


def module_traversal(hidden: int = 8) -> dict[str, Any]:
    """Every way to list or reach what is inside a model."""
    model = Net(hidden=hidden)
    out: dict[str, Any] = {
        # children: direct submodules only. modules: the whole tree, self included.
        "named_children()": [name for name, _ in model.named_children()],
        "len(list(children()))": len(list(model.children())),
        "named_modules()": [name or "(root)" for name, _ in model.named_modules()],
        "len(list(modules()))": len(list(model.modules())),
        "named_parameters()": {n: tuple(p.shape) for n, p in model.named_parameters()},
        "named_buffers()": {n: tuple(b.shape) for n, b in model.named_buffers()},
        # recurse=False restricts the listing to tensors owned by this module itself.
        "named_parameters(recurse=False)": [n for n, _ in model.named_parameters(recurse=False)],
        "parameter count": sum(p.numel() for p in model.parameters()),
        "buffer count": sum(b.numel() for b in model.buffers()),
    }
    # Dotted paths are the same strings the state dict uses as keys.
    out["get_submodule('body.1.linear')"] = repr(model.get_submodule("body.1.linear"))
    out["get_parameter('head.bias').shape"] = tuple(model.get_parameter("head.bias").shape)
    out["get_buffer('norm.running_var').shape"] = tuple(model.get_buffer("norm.running_var").shape)

    # Replacing a layer by path: the usual way to swap the head of a pretrained model.
    model.set_submodule("head", nn.Linear(hidden, 5))
    out["after set_submodule('head', Linear(hidden, 5))"] = repr(model.head)
    # add_module and register_module are the same call; plain attribute assignment
    # does the same too. They exist for names that are not valid identifiers.
    model.add_module("extra", nn.Identity())
    model.register_module("drop", nn.Dropout(0.1))
    out["children after add_module / register_module"] = [n for n, _ in model.named_children()]
    # repr() nests the children's repr and each module's extra_repr().
    out["repr(Scaler(3))"] = repr(Scaler(3))
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(module_traversal())
