"""Gallery of two-argument functions

From torch-tour core/04, Elementwise math, broadcasting and reductions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t04_math_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

Fn2 = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def binary_families() -> dict[str, dict[str, Fn2]]:
    """family -> {label: function of two tensors}."""
    return {
        "arithmetic": {
            "add": torch.add,
            "sub": torch.sub,
            "mul": torch.mul,
            "div": torch.div,
            # A negative base with a fractional exponent has no real result: nan.
            "pow": torch.pow,
            "atan2(y, x)": lambda x, y: torch.atan2(y, x),
            "hypot": torch.hypot,
            "copysign": torch.copysign,
        },
        "division and remainder": {
            "div": torch.div,
            "div(rounding_mode='trunc')": lambda x, y: torch.div(x, y, rounding_mode="trunc"),
            "div(rounding_mode='floor')": lambda x, y: torch.div(x, y, rounding_mode="floor"),
            "floor_divide": torch.floor_divide,
            # fmod takes the sign of the dividend, remainder the sign of the divisor.
            "fmod": torch.fmod,
            "remainder": torch.remainder,
        },
        "max, min and log-space sums": {
            "maximum": torch.maximum,
            "minimum": torch.minimum,
            "fmax": torch.fmax,
            "fmin": torch.fmin,
            # log(exp(x) + exp(y)) without overflow; the base-2 twin uses 2**x.
            "logaddexp": torch.logaddexp,
            "logaddexp2": torch.logaddexp2,
            "xlogy": torch.xlogy,
            "heaviside": torch.heaviside,
        },
    }


def binary_gallery(family: str = "arithmetic", points: int = 60) -> dict[str, Any]:
    """Evaluate a family of two-argument functions on a square grid of (x, y)."""
    families = binary_families()
    if family not in families:
        raise ValueError(f"family must be one of {list(families)}")
    # An even number of points keeps 0 itself off the grid, where div and
    # fmod would produce inf and nan.
    axis = torch.linspace(-3, 3, points, dtype=torch.float64)
    # indexing="xy": the first output varies along columns, like the x of a plot.
    x, y = torch.meshgrid(axis, axis, indexing="xy")
    return {
        "family": family,
        "axis": axis,
        "surfaces": {name: fn(x, y) for name, fn in families[family].items()},
        "choices": list(families),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(binary_gallery())
