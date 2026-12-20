"""The float8 formats: range against precision

From torch-tour torchao/05, Float8 training. Runs on its own; needs torch.

Generated from src/torch_tour/ecosystem/torchao/t05_float8.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch

# Module-level names only, no torch dtype objects that a missing extra could break.
FORMATS = ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz", "float8_e8m0fnu")


def _all_values(dtype: torch.dtype) -> torch.Tensor:
    """Every bit pattern of an 8-bit format, decoded to float32."""
    return torch.arange(256, dtype=torch.uint8).view(dtype).float()


def float8_formats() -> dict[str, Any]:
    """Decode all 256 bit patterns of each 8-bit float format and compare them."""
    rows = []
    for name in FORMATS:
        dtype = getattr(torch, name)
        info = torch.finfo(dtype)
        values = _all_values(dtype)
        finite = values[values.isfinite()]
        positive = finite[finite > 0]
        rows.append(
            {
                "dtype": name,
                "max": info.max,
                "smallest normal": info.smallest_normal,
                # Subnormals extend the range below the smallest normal number
                # with fewer significant bits; e8m0 has none.
                "smallest positive": float(positive.min()),
                # eps: the gap above 1.0. 0.125 means steps of 12.5 % near 1.
                "eps": info.eps,
                "distinct finite values": int(finite.unique().numel()),
                "NaN patterns": int(values.isnan().sum()),
                "inf patterns": int(values.isinf().sum()),
            }
        )
    probes = torch.tensor([1e-6, 3e-3, 0.1, 0.3, 1.1, 300.0, 1000.0, 1e5])
    casts = [
        {
            "value": float(v),
            # Direct casts, no scale: what happens to numbers outside the range.
            "as float8_e4m3fn": float(v.to(torch.float8_e4m3fn).float()),
            "as float8_e5m2": float(v.to(torch.float8_e5m2).float()),
            "as bfloat16": float(v.to(torch.bfloat16).float()),
        }
        for v in probes
    ]
    return {
        "rows": rows,
        "casts": casts,
        # Positive values of the two training formats, for the number-line plot.
        "e4m3 values": _all_values(torch.float8_e4m3fn).unique(),
        "e5m2 values": _all_values(torch.float8_e5m2).unique(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(float8_formats())
