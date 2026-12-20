"""Gallery of pointwise functions

From torch-tour core/04, Elementwise math, broadcasting and reductions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t04_math_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

Fn = Callable[[torch.Tensor], torch.Tensor]


def unary_families() -> dict[str, tuple[tuple[float, float], dict[str, Fn]]]:
    """family -> ((x_min, x_max), {label: function of one tensor})."""
    return {
        "trigonometric": (
            (-2 * torch.pi, 2 * torch.pi),
            {"sin": torch.sin, "cos": torch.cos, "tan": torch.tan, "sinc": torch.sinc},
        ),
        "inverse trigonometric": (
            # asin and acos are only defined on [-1, 1]; outside they return nan.
            (-2.0, 2.0),
            {"asin": torch.asin, "acos": torch.acos, "atan": torch.atan},
        ),
        "hyperbolic": (
            (-3.0, 3.0),
            {
                "sinh": torch.sinh,
                "cosh": torch.cosh,
                "tanh": torch.tanh,
                "asinh": torch.asinh,
                "acosh": torch.acosh,
                "atanh": torch.atanh,
            },
        ),
        "exponential and logarithm": (
            (-2.0, 4.0),
            {
                "exp": torch.exp,
                "exp2": torch.exp2,
                # expm1 and log1p are exp(x) - 1 and log(1 + x) computed without
                # the cancellation that ruins them for tiny x.
                "expm1": torch.expm1,
                "log": torch.log,
                "log2": torch.log2,
                "log10": torch.log10,
                "log1p": torch.log1p,
                "sigmoid": torch.sigmoid,
                "logit": torch.logit,
            },
        ),
        "powers and roots": (
            (-2.0, 4.0),
            {
                "square": torch.square,
                "pow(x, 3)": lambda x: torch.pow(x, 3),
                "pow(2, x)": lambda x: torch.pow(2, x),
                # float_power always computes in float64 (complex128), whatever comes in.
                "float_power(x, 0.5)": lambda x: torch.float_power(x, 0.5),
                "sqrt": torch.sqrt,
                "rsqrt": torch.rsqrt,
                "reciprocal": torch.reciprocal,
            },
        ),
        "rounding": (
            (-2.5, 2.5),
            {
                "floor": torch.floor,
                "ceil": torch.ceil,
                # round goes to the nearest even integer at .5 ("banker's rounding").
                "round": torch.round,
                "trunc": torch.trunc,
                "fix": torch.fix,
                "frac": torch.frac,
                "round(decimals=1)": lambda x: torch.round(x, decimals=1),
            },
        ),
        "sign and magnitude": (
            (-2.0, 2.0),
            {
                "abs": torch.abs,
                "neg": torch.neg,
                "positive": torch.positive,
                "sign": torch.sign,
                # sgn equals sign for real input and extends it to complex numbers.
                "sgn": torch.sgn,
                "signbit": lambda x: torch.signbit(x).float(),
                # The second argument is the value at exactly 0. It must have
                # the dtype of the first: heaviside does not promote.
                "heaviside(x, 0.5)": lambda x: torch.heaviside(x, x.new_tensor(0.5)),
                "copysign(1, x)": lambda x: torch.copysign(torch.ones_like(x), x),
            },
        ),
        "clamp and interpolate": (
            (-2.0, 2.0),
            {
                "clamp(x, -1, 1)": lambda x: torch.clamp(x, -1, 1),
                "clamp(x, min=0)": lambda x: torch.clamp(x, min=0),
                "clip(x, max=0.5)": lambda x: torch.clip(x, max=0.5),
                # lerp(start, end, w) = start + w * (end - start); here w runs along x.
                # (Like heaviside, lerp wants all three tensors in one dtype.)
                "lerp(-1, 3, x)": lambda x: torch.lerp(x.new_tensor(-1.0), x.new_tensor(3.0), x),
                "deg2rad": torch.deg2rad,
                "rad2deg": torch.rad2deg,
            },
        ),
        "special functions": (
            (-3.0, 3.0),
            {
                "erf": torch.erf,
                "erfc": torch.erfc,
                "erfinv": torch.erfinv,
                "lgamma": torch.lgamma,
                "digamma": torch.digamma,
                "polygamma(1, x)": lambda x: torch.polygamma(1, x),
                # mvlgamma is only meaningful for x > (p - 1) / 2. torch does not
                # check and returns numbers elsewhere, so the rest is masked here.
                "mvlgamma(x, p=2)": lambda x: torch.where(
                    x > 0.5, torch.mvlgamma(x, p=2), torch.nan
                ),
                "i0": torch.i0,
                "igamma(2, x)": lambda x: torch.igamma(torch.full_like(x, 2.0), x),
                "igammac(2, x)": lambda x: torch.igammac(torch.full_like(x, 2.0), x),
                "xlogy(x, x)": lambda x: torch.xlogy(x, x),
            },
        ),
    }


def pointwise_gallery(family: str = "trigonometric", points: int = 401) -> dict[str, Any]:
    """Evaluate one family of elementwise functions on a grid of x values.

    Where a function is undefined (log of a negative number, asin outside
    [-1, 1]) torch returns nan instead of raising; the plots show those
    stretches as gaps.
    """
    families = unary_families()
    if family not in families:
        raise ValueError(f"family must be one of {list(families)}")
    (low, high), functions = families[family]
    # float64 so that the curves are limited by the functions, not by rounding.
    x = torch.linspace(low, high, points, dtype=torch.float64)
    return {
        "family": family,
        "x": x,
        "curves": {name: fn(x) for name, fn in functions.items()},
        "choices": list(families),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(pointwise_gallery())
