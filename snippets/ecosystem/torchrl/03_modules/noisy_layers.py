"""Noisy layers: exploration learned in the weights

From torch-tour torchrl/03, Modules: actors, values, distributions, exploration. Runs on its own; needs torch, torchrl.

Generated from src/torch_tour/ecosystem/torchrl/t03_modules.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchrl.envs as rl_envs
import torchrl.modules as rl_modules


def noisy_layers(seed: int = 0) -> dict[str, Any]:
    """NoisyLinear adds learnable noise (sigma) to its weights.

    The noise sample is fixed until `reset_noise` is applied (typically after
    each optimizer step), and it is only used when the exploration type is
    RANDOM; under DETERMINISTIC the layer uses its mean weights.
    """
    torch.manual_seed(seed)
    layer = rl_modules.NoisyLinear(4, 2)
    # A constant input makes any change in the output a change in the weights.
    x = torch.ones(1, 4)
    random, deterministic = rl_envs.ExplorationType.RANDOM, rl_envs.ExplorationType.DETERMINISTIC
    with torch.no_grad():
        with rl_envs.set_exploration_type(random):
            first, again = layer(x), layer(x)
            layer.apply(rl_modules.reset_noise)
            resampled = layer(x)
        with rl_envs.set_exploration_type(deterministic):
            mean_only = layer(x)
    return {
        "parameters": [n for n, _ in layer.named_parameters()],
        "noise buffers": [n for n, _ in layer.named_buffers()],
        "RANDOM: same output until reset_noise": bool(torch.equal(first, again)),
        "RANDOM: output after reset_noise differs": not torch.equal(first, resampled),
        "DETERMINISTIC uses weight_mu only": bool(
            torch.allclose(mean_only, x @ layer.weight_mu.T + layer.bias_mu)
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(noisy_layers())
