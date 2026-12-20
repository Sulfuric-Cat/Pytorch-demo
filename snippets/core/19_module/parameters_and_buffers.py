"""Parameters, buffers and plain attributes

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


def parameters_and_buffers(features: int = 3) -> list[dict[str, Any]]:
    """Where each kind of tensor shows up: optimizer, state dict, dtype conversion.

    The row to remember is the last one. A tensor stored as a plain attribute is
    invisible to the module, so it is not trained, not saved and not moved, and
    the first sign is a device mismatch error on a GPU machine.
    """
    m = Scaler(features)
    params = dict(m.named_parameters())
    buffers = dict(m.named_buffers())
    saved = m.state_dict()
    # A dtype conversion stands in for a device move: both go through the same
    # code path (Module._apply), and this one can be observed on a CPU-only machine.
    m.double()
    rows = []
    for name in ("weight", "bias", "running_mean", "steps", "cache", "forgotten"):
        t = getattr(m, name)
        rows.append(
            {
                "attribute": name,
                "type": type(t).__name__,
                "in parameters()": name in params,
                "in buffers()": name in buffers,
                "in state_dict()": name in saved,
                "requires_grad": t.requires_grad,
                # Integer buffers keep their dtype: .double() only casts floating point.
                "dtype after .double()": str(t.dtype).removeprefix("torch."),
            }
        )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(parameters_and_buffers())
