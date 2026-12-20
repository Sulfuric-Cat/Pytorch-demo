"""A custom parametrization: a weight that stays symmetric

From torch-tour core/25, Initialization, parametrization and pruning. Runs on its own; needs torch.

Generated from src/torch_tour/core/t25_init_parametrize.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parametrize


class Symmetric(nn.Module):
    """Parametrize a square matrix as symmetric: build it from the upper triangle."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return x.triu() + x.triu(1).transpose(-1, -2)

    def right_inverse(self, a: torch.Tensor) -> torch.Tensor:
        # Given a (symmetric) matrix, return an unconstrained tensor that maps
        # to it. Assigning to layer.weight goes through this function.
        return a.triu()


class Scaled(nn.Module):
    """A second parametrization, chained after Symmetric: multiply by a constant."""

    def __init__(self, factor: float) -> None:
        super().__init__()
        self.factor = factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.factor * x

    def right_inverse(self, a: torch.Tensor) -> torch.Tensor:
        return a / self.factor


def custom_parametrization(steps: int = 20, leave_parametrized: bool = True) -> dict[str, Any]:
    """Store an unconstrained tensor, expose a constrained weight computed from it.

    `register_parametrization` replaces `layer.weight` by a property: reading
    it runs the parametrization on `parametrizations.weight.original`. The
    optimizer trains the original, so the constraint holds after every step
    without any projection code in the training loop.
    """
    torch.manual_seed(0)
    layer = nn.Linear(4, 4)
    symmetric = Symmetric()
    parametrize.register_parametrization(layer, "weight", symmetric)
    parametrize.register_parametrization(layer, "weight", Scaled(2.0))
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.1)
    x, y = torch.randn(16, 4), torch.randn(16, 4)
    for _ in range(steps):
        optimizer.zero_grad()
        F.mse_loss(layer(x), y).backward()
        optimizer.step()
    weight = layer.weight.detach()

    symmetric.calls = 0
    for _ in range(3):
        layer.weight  # noqa: B018 (each access recomputes the parametrization)
    uncached = symmetric.calls
    symmetric.calls = 0
    # Inside `cached()` the weight is computed once and reused, which matters
    # when a module reads it many times per forward (for example in an RNN loop).
    with parametrize.cached():
        for _ in range(3):
            layer.weight  # noqa: B018
    cached_calls = symmetric.calls

    # Assigning a value runs right_inverse down the chain.
    with torch.no_grad():
        layer.weight = torch.eye(4)
    assigned = layer.weight.detach().clone()

    target = nn.Linear(4, 4)
    parametrize.transfer_parametrizations_and_params(layer, target, "weight")
    facts: dict[str, Any] = {
        "parameter names": [n for n, _ in layer.named_parameters()],
        "type(layer)": type(layer).__name__,
        "type_before_parametrizations(layer)": parametrize.type_before_parametrizations(
            layer
        ).__name__,
        "type(layer.parametrizations.weight)": type(layer.parametrizations.weight).__name__,
        "is a ParametrizationList": isinstance(
            layer.parametrizations.weight, parametrize.ParametrizationList
        ),
        "is_parametrized(layer, 'weight')": parametrize.is_parametrized(layer, "weight"),
        "is_parametrized(layer, 'bias')": parametrize.is_parametrized(layer, "bias"),
        f"weight symmetric after {steps} SGD steps": bool(torch.allclose(weight, weight.T)),
        "parametrization calls for 3 reads": uncached,
        "... inside parametrize.cached()": cached_calls,
        "after layer.weight = I: weight": assigned.diagonal().tolist(),
        "transfer_parametrizations_and_params: target parametrized": parametrize.is_parametrized(
            target, "weight"
        ),
        "... target weight == source weight": bool(torch.equal(target.weight, layer.weight)),
    }
    original = layer.parametrizations.weight.original.detach().clone()
    parametrize.remove_parametrizations(layer, "weight", leave_parametrized=leave_parametrized)
    facts["after remove_parametrizations: type"] = type(layer).__name__
    # leave_parametrized=True keeps the constrained value; False puts the raw
    # original tensor back as the weight.
    facts["weight == last constrained value"] = bool(torch.equal(layer.weight, assigned))
    facts["weight == raw original"] = bool(torch.equal(layer.weight, original))
    return {"weight": weight, "original": original, "facts": facts}


if __name__ == "__main__":
    from pprint import pprint

    pprint(custom_parametrization())
