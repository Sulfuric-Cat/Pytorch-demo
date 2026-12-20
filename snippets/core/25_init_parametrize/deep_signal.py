"""Signal propagation through a deep MLP

From torch-tour core/25, Initialization, parametrization and pruning. Runs on its own; needs torch.

Generated from src/torch_tour/core/t25_init_parametrize.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


@contextlib.contextmanager
def single_thread() -> Iterator[None]:
    """Run many tiny ops on one intra-op thread, then restore the setting.

    For matrices this small, a thread pool costs more than it saves, and on a
    busy machine its waiting threads can make the demo many times slower.
    """
    saved = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(saved)


ACTIVATIONS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "linear": lambda x: x,
    "tanh": torch.tanh,
    "relu": F.relu,
    "leaky_relu": lambda x: F.leaky_relu(x, 0.01),
    "sigmoid": torch.sigmoid,
}


def _init_layer(layer: nn.Linear, init: str, activation: str, g: torch.Generator) -> None:
    """Apply one initialization scheme to a Linear layer, biases zero."""
    gain = nn.init.calculate_gain(activation, 0.01 if activation == "leaky_relu" else None)
    w = layer.weight
    if init == "default (PyTorch)":
        # What nn.Linear already did: kaiming_uniform_ with a=sqrt(5), i.e.
        # U(-1/sqrt(fan_in), 1/sqrt(fan_in)), whatever the activation.
        layer.reset_parameters()
    elif init == "normal std=1":
        nn.init.normal_(w, 0.0, 1.0, generator=g)
    elif init == "normal std=0.01":
        nn.init.normal_(w, 0.0, 0.01, generator=g)
    elif init == "xavier_normal (with gain)":
        nn.init.xavier_normal_(w, gain=gain, generator=g)
    elif init == "kaiming_normal":
        a = 0.01 if activation == "leaky_relu" else 0
        nn.init.kaiming_normal_(w, a=a, nonlinearity=activation, generator=g)
    else:
        nn.init.orthogonal_(w, gain=gain, generator=g)
    # Zero biases so the comparison is about the weights alone.
    nn.init.zeros_(layer.bias)


def _propagate(
    init: str, activation: str, depth: int, width: int, seed: int
) -> tuple[list[float], list[float]]:
    """Std of every layer's output, and of the gradient arriving at it."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    layers = [nn.Linear(width, width) for _ in range(depth)]
    for layer in layers:
        _init_layer(layer, init, activation, g)
    act = ACTIVATIONS[activation]
    h = torch.randn(128, width, generator=g)
    outputs = []
    for layer in layers:
        h = act(layer(h))
        # Keep the gradient of intermediate (non-leaf) tensors for inspection.
        h.retain_grad()
        outputs.append(h)
    # A random linear read-out as the loss: unit-scale gradients enter at the top.
    (h * torch.randn(h.shape, generator=g)).sum().backward()
    return [float(o.detach().std()) for o in outputs], [float(o.grad.std()) for o in outputs]


def deep_signal(
    init: str = "default (PyTorch)",
    activation: str = "tanh",
    depth: int = 20,
    width: int = 256,
    seed: int = 0,
) -> dict[str, Any]:
    """Push a unit-variance batch through `depth` Linear + activation layers.

    Each layer multiplies the spread of the signal by roughly
    gain x std(weight) x sqrt(fan_in). Below 1 the forward signal and the
    backward gradient shrink geometrically (vanishing), above 1 they grow
    (exploding). Xavier and Kaiming pick std(weight) so that the factor is 1
    for the chosen activation; `calculate_gain` supplies the activation's part.
    """
    # Twenty small matmuls: one thread is faster than a contended pool.
    with single_thread():
        forward, backward = _propagate(init, activation, depth, width, seed)
    return {
        "layers": [str(i) for i in range(1, depth + 1)],
        "std of activations": forward,
        "std of gradients": backward,
        "last / first activation std": forward[-1] / forward[0],
        "first / last gradient std": backward[0] / backward[-1],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(deep_signal())
