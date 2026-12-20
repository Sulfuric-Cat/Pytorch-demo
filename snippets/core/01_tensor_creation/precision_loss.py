"""Precision: the same number in different dtypes

From torch-tour core/01, Tensor creation, dtypes and devices. Runs on its own; needs torch.

Generated from src/torch_tour/core/t01_tensor_creation.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def precision_loss(value: float = 16777217.0) -> list[dict[str, Any]]:
    """Store `value` in each dtype and report what comes back.

    The default, 2**24 + 1, is the first integer float32 cannot represent, which
    is why large counters and indices must not be kept in float32.
    """
    rows = []
    for dtype in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.int8,
        torch.int32,
        torch.int64,
    ):
        # Integer dtypes wrap around on overflow instead of raising, so the cast
        # goes through float64 -> int64 -> dtype to show the wrapped value.
        if dtype.is_floating_point:
            stored = torch.tensor(value, dtype=torch.float64).to(dtype)
        else:
            stored = torch.tensor(int(value), dtype=torch.int64).to(dtype)
        back = stored.to(torch.float64).item()
        rows.append(
            {
                "dtype": _name(dtype),
                "stored": back,
                "absolute error": abs(back - value),
                "exact": back == value,
            }
        )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(precision_loss())
