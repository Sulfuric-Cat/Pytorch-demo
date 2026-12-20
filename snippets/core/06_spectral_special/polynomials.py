"""Orthogonal polynomials

From torch-tour core/06, FFT, signal windows and special functions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t06_spectral_special.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

SP = torch.special


def polynomial_families() -> dict[str, tuple[tuple[float, float], Callable]]:
    """name -> ((x_min, x_max), function(x, n))."""
    return {
        # Chebyshev polynomials of the four kinds live on [-1, 1]...
        "chebyshev_polynomial_t": ((-1.0, 1.0), SP.chebyshev_polynomial_t),
        "chebyshev_polynomial_u": ((-1.0, 1.0), SP.chebyshev_polynomial_u),
        "chebyshev_polynomial_v": ((-1.0, 1.0), SP.chebyshev_polynomial_v),
        "chebyshev_polynomial_w": ((-1.0, 1.0), SP.chebyshev_polynomial_w),
        # ...and the shifted ones are the same curves moved to [0, 1].
        "shifted_chebyshev_polynomial_t": ((0.0, 1.0), SP.shifted_chebyshev_polynomial_t),
        "shifted_chebyshev_polynomial_u": ((0.0, 1.0), SP.shifted_chebyshev_polynomial_u),
        "shifted_chebyshev_polynomial_v": ((0.0, 1.0), SP.shifted_chebyshev_polynomial_v),
        "shifted_chebyshev_polynomial_w": ((0.0, 1.0), SP.shifted_chebyshev_polynomial_w),
        # Hermite: "physicists'" H and "probabilists'" He differ by scaling.
        "hermite_polynomial_h": ((-2.0, 2.0), SP.hermite_polynomial_h),
        "hermite_polynomial_he": ((-3.0, 3.0), SP.hermite_polynomial_he),
        "laguerre_polynomial_l": ((0.0, 8.0), SP.laguerre_polynomial_l),
        "legendre_polynomial_p": ((-1.0, 1.0), SP.legendre_polynomial_p),
    }


def polynomials(
    family: str = "chebyshev_polynomial_t", max_degree: int = 4, points: int = 201
) -> dict[str, Any]:
    """Degrees 0 to `max_degree` of one polynomial family from `torch.special`.

    Each family is orthogonal under its own weight on its own interval, which
    makes it a well-conditioned basis for fitting (compare the monomials
    1, x, x², ... whose design matrix degrades quickly; see core/05).
    """
    families = polynomial_families()
    if family not in families:
        raise ValueError(f"family must be one of {list(families)}")
    (low, high), polynomial = families[family]
    x = torch.linspace(low, high, points, dtype=torch.float64)
    # The degree is passed as a tensor and broadcasts against x.
    curves = {f"n = {n}": polynomial(x, torch.tensor(n)) for n in range(max_degree + 1)}
    out: dict[str, Any] = {"family": family, "x": x, "curves": curves, "choices": list(families)}
    if family == "chebyshev_polynomial_t":
        # The defining property of T_n: T_n(cos θ) = cos(n θ).
        theta = torch.linspace(0, torch.pi, 50, dtype=torch.float64)
        n = torch.tensor(max_degree)
        out["T_n(cos θ) == cos(n θ)"] = bool(
            torch.allclose(polynomial(theta.cos(), n), (max_degree * theta).cos(), atol=1e-9)
        )
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(polynomials())
