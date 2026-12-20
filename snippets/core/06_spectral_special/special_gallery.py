"""Gallery of special functions

From torch-tour core/06, FFT, signal windows and special functions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t06_spectral_special.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

SP = torch.special


def special_families() -> dict[str, tuple[tuple[float, float], dict[str, Callable]]]:
    """family -> ((x_min, x_max), {label: function of one tensor})."""

    def two(value: float) -> Callable[[torch.Tensor], torch.Tensor]:
        # Several functions take a second tensor argument of the same dtype.
        return lambda x: torch.full_like(x, value)

    return {
        "error functions and the normal distribution": (
            (-3.0, 3.0),
            {
                "erf": SP.erf,
                "erfc": SP.erfc,
                # erfcx = exp(x²) erfc(x): erfc with its steep decay divided out.
                "erfcx": SP.erfcx,
                "erfinv": SP.erfinv,
                # ndtr is the standard normal CDF, ndtri its inverse (the
                # quantile function), log_ndtr its logarithm.
                "ndtr": SP.ndtr,
                "ndtri": SP.ndtri,
                "log_ndtr": SP.log_ndtr,
            },
        ),
        "gamma family": (
            (-3.0, 5.0),
            {
                # log|Γ(x)|: poles at 0, -1, -2, ...
                "gammaln": SP.gammaln,
                # digamma is the derivative of gammaln; psi is another name for it.
                "digamma": SP.digamma,
                "psi": SP.psi,
                "polygamma(1, x)": lambda x: SP.polygamma(1, x),
                "polygamma(2, x)": lambda x: SP.polygamma(2, x),
                # The multivariate log-gamma, meaningful for x > (p - 1) / 2 only.
                "multigammaln(x, p=2)": lambda x: torch.where(
                    x > 0.5, SP.multigammaln(x, 2), torch.nan
                ),
                # The regularized incomplete gamma functions: the CDF of a
                # gamma distribution with shape 2, and one minus it.
                "gammainc(2, x)": lambda x: SP.gammainc(two(2.0)(x), x),
                "gammaincc(2, x)": lambda x: SP.gammaincc(two(2.0)(x), x),
            },
        ),
        "Bessel functions": (
            (-10.0, 20.0),
            {
                "bessel_j0": SP.bessel_j0,
                "bessel_j1": SP.bessel_j1,
                # The second-kind functions are singular at 0 and undefined below.
                "bessel_y0": SP.bessel_y0,
                "bessel_y1": SP.bessel_y1,
                # sin(x) / x
                "spherical_bessel_j0": SP.spherical_bessel_j0,
                "airy_ai": SP.airy_ai,
            },
        ),
        "modified Bessel functions": (
            (-4.0, 4.0),
            {
                "i0": SP.i0,
                "i1": SP.i1,
                # The e-suffixed versions are scaled by exp(-|x|) and stay bounded.
                "i0e": SP.i0e,
                "i1e": SP.i1e,
                "modified_bessel_i0": SP.modified_bessel_i0,
                "modified_bessel_i1": SP.modified_bessel_i1,
                "modified_bessel_k0": SP.modified_bessel_k0,
                "modified_bessel_k1": SP.modified_bessel_k1,
                # Scaled by exp(x), which cancels the exponential decay of K.
                "scaled_modified_bessel_k0": SP.scaled_modified_bessel_k0,
                "scaled_modified_bessel_k1": SP.scaled_modified_bessel_k1,
            },
        ),
        "logistic, entropy and friends": (
            (-2.0, 2.0),
            {
                "expit": SP.expit,  # the sigmoid
                "logit": SP.logit,  # its inverse, defined on (0, 1)
                "log1p": SP.log1p,
                "expm1": SP.expm1,
                "exp2": SP.exp2,
                "sinc": SP.sinc,  # sin(pi x) / (pi x)
                "round": SP.round,
                # entr = -x ln(x): one term of an entropy sum; -inf for x < 0.
                "entr": SP.entr,
                "xlogy(x, x)": lambda x: SP.xlogy(x, x),
                "xlog1py(x, x)": lambda x: SP.xlog1py(x, x),
            },
        ),
        "zeta": (
            (1.05, 6.0),
            {
                # The Hurwitz zeta function sum_k 1 / (k + q)^x; q = 1 is Riemann's.
                "zeta(x, 1)": lambda x: SP.zeta(x, two(1.0)(x)),
                "zeta(x, 2)": lambda x: SP.zeta(x, two(2.0)(x)),
                "zeta(x, 0.5)": lambda x: SP.zeta(x, two(0.5)(x)),
                "zeta(2, x)": lambda x: SP.zeta(two(2.0)(x), x),
            },
        ),
    }


def special_gallery(
    family: str = "error functions and the normal distribution", points: int = 601
) -> dict[str, Any]:
    """Evaluate one family of `torch.special` functions on a grid of x values."""
    families = special_families()
    if family not in families:
        raise ValueError(f"family must be one of {list(families)}")
    (low, high), functions = families[family]
    # float64 because several curves (erfcx, gammaln, the Bessel K functions)
    # span many orders of magnitude, and float32 rounding would show as noise.
    x = torch.linspace(low, high, points, dtype=torch.float64)
    return {
        "family": family,
        "x": x,
        # Outside a function's domain the result is nan or inf rather than an
        # error, so every curve can be evaluated on the whole grid and the
        # plot simply shows a gap there.
        "curves": {name: fn(x) for name, fn in functions.items()},
        # Returned so that the notebook's dropdown never lists a family that
        # does not exist.
        "choices": list(families),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(special_gallery())
