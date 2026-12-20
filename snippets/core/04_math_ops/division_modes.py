"""Integer division and remainders

From torch-tour core/04, Elementwise math, broadcasting and reductions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t04_math_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def division_modes() -> list[dict[str, Any]]:
    """Seven ways to divide, on operands of every sign combination.

    `/` on integer tensors gives floats (true division). The rounding variants
    differ only for negative results, which is exactly where bugs hide.
    """
    rows = []
    for a, b in ((7, 2), (-7, 2), (7, -2), (-7, -2)):
        x, y = torch.tensor(a), torch.tensor(b)
        rows.append(
            {
                "a": a,
                "b": b,
                "a / b  (div, true_divide)": torch.div(x, y).item(),
                # trunc rounds toward zero (what C does), floor toward minus infinity.
                "div(rounding_mode='trunc')": torch.div(x, y, rounding_mode="trunc").item(),
                "div(rounding_mode='floor')": torch.div(x, y, rounding_mode="floor").item(),
                # `//` is floor_divide: the same as rounding_mode="floor".
                "a // b  (floor_divide)": torch.floor_divide(x, y).item(),
                # fmod pairs with trunc: a == trunc(a / b) * b + fmod(a, b).
                "fmod(a, b)": torch.fmod(x, y).item(),
                # `%` is remainder and pairs with floor, like Python's %.
                "a % b  (remainder)": torch.remainder(x, y).item(),
            }
        )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(division_modes())
