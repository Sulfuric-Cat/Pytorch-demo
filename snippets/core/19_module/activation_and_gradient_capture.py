"""Capture activations and gradients of every layer

From torch-tour core/19, Module anatomy, containers and hooks. Runs on its own; needs torch.

Generated from src/torch_tour/core/t19_module.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def activation_and_gradient_capture(
    depth: int = 8, width: int = 64, activation: str = "tanh", gain: float = 1.0, seed: int = 0
) -> dict[str, Any]:
    """Statistics per layer of a deep MLP, collected with forward and backward hooks.

    This is the standard diagnostic for vanishing or exploding signals: the
    activation spread should stay roughly constant with depth, and so should the
    gradient norm on the way back. Lower `gain` and both collapse toward zero.
    """
    acts = {"tanh": nn.Tanh, "relu": nn.ReLU, "sigmoid": nn.Sigmoid, "identity": nn.Identity}
    g = torch.Generator().manual_seed(seed)
    layers: list[nn.Module] = []
    for _ in range(depth):
        linear = nn.Linear(width, width)
        with torch.no_grad():
            # Standard deviation gain / sqrt(fan_in): gain 1 keeps the variance
            # of a linear layer's output equal to that of its input.
            linear.weight.copy_(torch.randn(width, width, generator=g) * gain / width**0.5)
            linear.bias.zero_()
        layers += [linear, acts[activation]()]
    head = nn.Linear(width, 1)
    with torch.no_grad():
        # Drawn from the same generator, so the whole demo depends on `seed` only.
        head.weight.copy_(torch.randn(1, width, generator=g) / width**0.5)
        head.bias.zero_()
    model = nn.Sequential(*layers, head)

    stats: dict[str, dict[str, float]] = {}
    handles = []

    def forward_hook(name: str):
        def hook(module: nn.Module, args: tuple, output: torch.Tensor) -> None:
            # Detach before reducing: the hook must not extend the autograd graph.
            output = output.detach()
            stats.setdefault(name, {})["activation std"] = float(output.std())
            stats[name]["activation mean"] = float(output.mean())

        return hook

    def backward_hook(name: str):
        def hook(module: nn.Module, grad_input: tuple, grad_output: tuple) -> None:
            # grad_output is the gradient of the loss w.r.t. this module's output.
            stats.setdefault(name, {})["gradient norm"] = float(grad_output[0].norm())

        return hook

    def backward_pre_hook(name: str):
        def hook(module: nn.Module, grad_output: tuple) -> None:
            # Runs before the module's backward; may return replacement gradients
            # (gradient clipping per layer is done this way). Here it only looks.
            stats.setdefault(name, {})["gradient max"] = float(grad_output[0].abs().max())

        return hook

    for index, module in enumerate(model):
        if isinstance(module, tuple(acts.values())):
            name = f"layer {index // 2 + 1}"
            handles.append(module.register_forward_hook(forward_hook(name)))
            # The full backward hook is the supported one. The older
            # register_backward_hook is deprecated: it reported wrong gradients
            # for modules made of several operations.
            handles.append(module.register_full_backward_hook(backward_hook(name)))
            handles.append(module.register_full_backward_pre_hook(backward_pre_hook(name)))
    try:
        x = torch.randn(256, width, generator=g)
        model(x).pow(2).mean().backward()
    finally:
        # A hook left behind keeps firing on every later call and leaks memory.
        for handle in handles:
            handle.remove()
    names = list(stats)
    return {
        "layers": names,
        "activation std": [stats[n]["activation std"] for n in names],
        "activation mean": [stats[n]["activation mean"] for n in names],
        "gradient norm": [stats[n]["gradient norm"] for n in names],
        "gradient max": [stats[n]["gradient max"] for n in names],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(activation_and_gradient_capture())
