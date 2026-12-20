"""What each dtype costs and can represent

From torch-tour core/01, Tensor creation, dtypes and devices. Runs on its own; needs numpy, torch.

Generated from src/torch_tour/core/t01_tensor_creation.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

# The dtypes worth knowing by name. Quantized dtypes (quint8, qint8) are left
# out on purpose: they are deprecated in favor of torchao (see docs/coverage.md).
DTYPES: tuple[torch.dtype, ...] = (
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.complex64,
    torch.complex128,
)


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def dtype_table() -> list[dict[str, Any]]:
    """Size and numeric limits of every dtype, from torch.finfo and torch.iinfo."""
    rows = []
    for dtype in DTYPES:
        row: dict[str, Any] = {
            "dtype": _name(dtype),
            "bytes": torch.empty((), dtype=dtype).element_size(),
            "kind": "complex"
            if dtype.is_complex
            else "float"
            if dtype.is_floating_point
            else "bool"
            if dtype == torch.bool
            else "integer",
        }
        if dtype.is_floating_point or dtype.is_complex:
            # For complex dtypes finfo describes each of the two float components.
            info = torch.finfo(dtype)
            row |= {
                "min": info.min,
                "max": info.max,
                "eps": info.eps,
                "decimal digits": round(float(-np.log10(info.eps)), 1),
            }
        elif dtype != torch.bool:
            ii = torch.iinfo(dtype)
            row |= {"min": ii.min, "max": ii.max, "eps": None, "decimal digits": None}
        else:
            row |= {"min": 0, "max": 1, "eps": None, "decimal digits": None}
        rows.append(row)
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(dtype_table())
