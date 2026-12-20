"""FlopCounterMode: the cost of a model in FLOPs

From torch-tour core/39, Profiler. Runs on its own; needs torch.

Generated from src/torch_tour/core/t39_profiler.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.utils.flop_counter import FlopCounterMode


def _cnn(width: int = 8) -> nn.Sequential:
    """A CNN small enough to profile in milliseconds, with one layer of each common kind."""
    return nn.Sequential(
        nn.Conv2d(3, width, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(width, 2 * width, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(2 * width, 10),
    )


def flop_counts(batch: int = 1, size: int = 32, width: int = 8, depth: int = 2) -> dict[str, Any]:
    """Count floating point operations per module, without timing anything.

    FLOPs do not depend on the machine or on its load, so they compare model
    designs fairly. They are not a speed measurement: memory traffic and
    operators without a formula (activations, pooling) are not counted. The
    built-in formulas count one multiply-add as two operations.
    """
    model = _cnn(width)
    x = torch.randn(batch, 3, size, size)
    # display=False keeps the mode from printing its table when the block ends.
    with FlopCounterMode(display=False, depth=depth) as counter:
        model(x)
    per_module = {
        name: sum(ops.values())
        for name, ops in counter.get_flop_counts().items()
        # "Global" repeats the total; the root module already shows it.
        if name != "Global"
    }
    return {
        "total flops": counter.get_total_flops(),
        "per module": per_module,
        "table": counter.get_table(depth),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(flop_counts())
