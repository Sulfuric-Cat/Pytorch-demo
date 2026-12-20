"""Constants

From torch-tour core/04, Elementwise math, broadcasting and reductions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t04_math_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch


def constants() -> dict[str, Any]:
    """The five module-level constants, and the two that do not behave like numbers."""
    x = torch.arange(3)
    return {
        # pi, e, inf and nan are plain Python floats, the same objects math has.
        "torch.pi": torch.pi,
        "torch.e": torch.e,
        "type(torch.pi)": type(torch.pi).__name__,
        "torch.pi == math.pi": torch.pi == math.pi,
        "torch.inf": torch.inf,
        "torch.inf - torch.inf": torch.inf - torch.inf,
        # nan is the only value that is not equal to itself, which is why
        # `x == torch.nan` can never find it; use torch.isnan.
        "torch.nan == torch.nan": torch.nan == torch.nan,
        "isnan(tensor(nan))": torch.isnan(torch.tensor(torch.nan)).item(),
        # newaxis is None under a readable name: indexing with it adds a dimension.
        "torch.newaxis is None": torch.newaxis is None,
        "arange(3)[:, torch.newaxis].shape": tuple(x[:, torch.newaxis].shape),
        "arange(3)[torch.newaxis, :].shape": tuple(x[torch.newaxis, :].shape),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(constants())
