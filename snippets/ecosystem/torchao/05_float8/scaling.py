"""Why scale before casting

From torch-tour torchao/05, Float8 training. Runs on its own; needs torch.

Generated from src/torch_tour/ecosystem/torchao/t05_float8.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def sqnr_db(reference: torch.Tensor, approx: torch.Tensor) -> float:
    """Signal-to-quantization-noise ratio in dB: higher is closer.

    Each extra bit of an ideal uniform quantizer adds about 6 dB.
    """
    noise = (reference - approx).float().norm()
    if float(noise) == 0.0:
        return float("inf")
    return float(20 * torch.log10(reference.float().norm() / noise))


def scaling(spread: float = 6.0, dtype_name: str = "float8_e4m3fn") -> dict[str, Any]:
    """Cast rows of very different magnitude to float8 without and with scales.

    A tensorwise scale maps the largest |value| of the whole tensor to the
    format's max, an axiswise (rowwise) scale does that per row. The values
    are divided by the scale before the cast and multiplied back after.
    """
    dtype = getattr(torch, dtype_name)
    fmax = torch.finfo(dtype).max
    generator = torch.Generator().manual_seed(0)
    # Row r has magnitude 10**(r * spread / 7 - spread / 2): from tiny to huge.
    exponents = torch.linspace(-spread / 2, spread / 2, 8)
    x = torch.randn(8, 64, generator=generator) * (10**exponents).unsqueeze(1)

    def roundtrip(scale: torch.Tensor) -> torch.Tensor:
        # Clamp before the cast: values above the max would become NaN or
        # saturate depending on the format, so the recipes clamp explicitly.
        scaled = (x * scale).clamp(-fmax, fmax)
        return scaled.to(dtype).float() / scale

    variants = {
        "no scale": roundtrip(torch.tensor(1.0)),
        "tensorwise scale": roundtrip(fmax / x.abs().max()),
        "rowwise (axiswise) scale": roundtrip(fmax / x.abs().amax(dim=1, keepdim=True)),
    }
    per_row = {
        name: [max(min(sqnr_db(x[r], y[r]), 60.0), -10.0) for r in range(8)]
        for name, y in variants.items()
    }
    return {
        "row magnitude": (10**exponents).tolist(),
        "SQNR per row (dB, clipped to [-10, 60])": per_row,
        "overall SQNR dB": {name: sqnr_db(x, y) for name, y in variants.items()},
        "zeros after the roundtrip (underflow)": {
            name: int((y == 0).sum()) for name, y in variants.items()
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(scaling())
