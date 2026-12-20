"""float16 range: why small gradients vanish

From torch-tour core/30, Automatic mixed precision. Runs on its own; needs torch.

Generated from src/torch_tour/core/t30_amp.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch


def float16_range(scale_power: int = 16) -> dict[str, Any]:
    """Cast magnitudes from 1e-12 to 1e6 to float16 and measure what survives.

    float16 has 5 exponent bits: nothing below about 6e-8 survives (it rounds
    to zero) and nothing above 65504 (it becomes inf). Gradients of real
    networks often lie around 1e-8 to 1e-5. Multiplying by a scale such as
    2**16 before the cast and dividing in float32 afterwards moves them into
    the range. bfloat16 has float32's 8 exponent bits and needs no scaling,
    at the price of fewer significant digits.
    """
    scale = 2.0**scale_power
    exponents = torch.linspace(-12, 6, 181, dtype=torch.float64)
    values = 10.0**exponents

    def error(rounded: torch.Tensor) -> list[float]:
        # Relative error, with "lost" (zero or inf) shown as 1. Values that
        # happen to be exact (powers of two) would have error 0, which a log
        # axis cannot show, so errors below 1e-6 are drawn at 1e-6.
        rel = ((rounded.double() - values) / values).abs()
        lost = (rounded == 0) | rounded.isinf()
        return torch.where(lost, torch.ones_like(rel), rel.clamp(1e-6, 1)).tolist()

    as_half = values.to(torch.float16)
    scaled = (values * scale).to(torch.float16).float() / scale
    as_bf16 = values.to(torch.bfloat16)
    f16, bf16 = torch.finfo(torch.float16), torch.finfo(torch.bfloat16)
    smallest_subnormal = 2.0**-24
    return {
        "log10 magnitude": exponents.tolist(),
        "relative error": {
            "float16": error(as_half),
            f"float16 after scaling by 2**{scale_power}": error(scaled),
            "bfloat16": error(as_bf16),
        },
        "marks": {
            "float16 smallest subnormal": [math.log10(smallest_subnormal)],
            "float16 smallest normal": [math.log10(f16.tiny)],
            "float16 max": [math.log10(f16.max)],
        },
        "float16: max": f16.max,
        "float16: smallest normal (finfo.tiny)": f16.tiny,
        "float16: smallest subnormal (2**-24)": smallest_subnormal,
        "float16: eps": f16.eps,
        "bfloat16: max": bf16.max,
        "bfloat16: smallest normal": bf16.tiny,
        "bfloat16: eps": bf16.eps,
        "1e-8 in float16": float(torch.tensor(1e-8).half()),
        f"1e-8 * 2**{scale_power} in float16, divided back": float(
            (torch.tensor(1e-8) * scale).half().float() / scale
        ),
        "largest magnitude that survives the scaling": f16.max / scale,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(float16_range())
