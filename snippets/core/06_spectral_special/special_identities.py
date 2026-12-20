"""Identities and aliases

From torch-tour core/06, FFT, signal windows and special functions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t06_spectral_special.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch

SP = torch.special


def special_identities() -> dict[str, Any]:
    """Known values and relations, as a check that each function is the one you think it is."""
    x = torch.linspace(0.1, 3.0, 30, dtype=torch.float64)
    p = torch.linspace(0.01, 0.99, 30, dtype=torch.float64)
    two = torch.full_like(x, 2.0)
    logits = torch.tensor([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]], dtype=torch.float64)

    def same(a: torch.Tensor, b: torch.Tensor) -> bool:
        return bool(torch.allclose(a, b, atol=1e-9, equal_nan=True))

    return {
        "zeta(2, 1) == pi² / 6": math.isclose(
            float(SP.zeta(torch.tensor(2.0).double(), torch.tensor(1.0).double())),
            math.pi**2 / 6,
            rel_tol=1e-12,
        ),
        "gammaln(5) == log(4!)": math.isclose(
            float(SP.gammaln(torch.tensor(5.0).double())), math.log(24), rel_tol=1e-12
        ),
        "psi is digamma": same(SP.psi(x), SP.digamma(x)),
        "polygamma(0, x) == digamma(x)": same(SP.polygamma(0, x), SP.digamma(x)),
        "polygamma(1, 1) == pi² / 6": math.isclose(
            float(SP.polygamma(1, torch.tensor(1.0).double())), math.pi**2 / 6, rel_tol=1e-9
        ),
        "gammainc(a, x) + gammaincc(a, x) == 1": same(
            SP.gammainc(two, x) + SP.gammaincc(two, x), torch.ones_like(x)
        ),
        "erf(x) + erfc(x) == 1": same(SP.erf(x) + SP.erfc(x), torch.ones_like(x)),
        "erfinv(erf(x)) == x": same(SP.erfinv(SP.erf(x)), x),
        "erfcx(x) == exp(x²) erfc(x)": same(SP.erfcx(x), torch.exp(x**2) * SP.erfc(x)),
        "ndtr(x) == (1 + erf(x / sqrt(2))) / 2": same(
            SP.ndtr(x), (1 + SP.erf(x / math.sqrt(2))) / 2
        ),
        "ndtri(ndtr(x)) == x": same(SP.ndtri(SP.ndtr(x)), x),
        "log_ndtr(x) == log(ndtr(x))": same(SP.log_ndtr(x), SP.ndtr(x).log()),
        "logit(expit(x)) == x": same(SP.logit(SP.expit(x)), x),
        "expit is torch.sigmoid": same(SP.expit(x), torch.sigmoid(x)),
        "entr(p) == -p log(p)": same(SP.entr(p), -p * p.log()),
        "entr(0) == 0 and entr(-1) == -inf": (
            float(SP.entr(torch.tensor(0.0))),
            float(SP.entr(torch.tensor(-1.0))),
        ),
        "sinc(0) == 1": float(SP.sinc(torch.tensor(0.0))) == 1.0,
        "spherical_bessel_j0(x) == sin(x) / x": same(SP.spherical_bessel_j0(x), x.sin() / x),
        "i0e(x) == exp(-|x|) i0(x)": same(SP.i0e(x), torch.exp(-x.abs()) * SP.i0(x)),
        "i1e(x) == exp(-|x|) i1(x)": same(SP.i1e(x), torch.exp(-x.abs()) * SP.i1(x)),
        "modified_bessel_i0 is i0": same(SP.modified_bessel_i0(x), SP.i0(x)),
        "modified_bessel_i1 is i1": same(SP.modified_bessel_i1(x), SP.i1(x)),
        "scaled_modified_bessel_k0(x) == exp(x) k0(x)": same(
            SP.scaled_modified_bessel_k0(x), torch.exp(x) * SP.modified_bessel_k0(x)
        ),
        "scaled_modified_bessel_k1(x) == exp(x) k1(x)": same(
            SP.scaled_modified_bessel_k1(x), torch.exp(x) * SP.modified_bessel_k1(x)
        ),
        # The Wronskian of J and Y: a classic cross-check of all four functions.
        "j1(x) y0(x) - j0(x) y1(x) == 2 / (pi x)": same(
            SP.bessel_j1(x) * SP.bessel_y0(x) - SP.bessel_j0(x) * SP.bessel_y1(x),
            2 / (torch.pi * x),
        ),
        "airy_ai(0) == 0.355028...": round(float(SP.airy_ai(torch.tensor(0.0).double())), 6),
        "multigammaln(x, 1) == gammaln(x)": same(SP.multigammaln(x, 1), SP.gammaln(x)),
        "exp2(x) == 2 ** x": same(SP.exp2(x), 2**x),
        "round([0.5, 1.5, 2.5])": SP.round(torch.tensor([0.5, 1.5, 2.5])).tolist(),
        "softmax rows sum to 1": same(SP.softmax(logits, dim=1).sum(dim=1), torch.ones(2).double()),
        "log_softmax == x - logsumexp(x)": same(
            SP.log_softmax(logits, dim=1), logits - SP.logsumexp(logits, dim=1, keepdim=True)
        ),
        "special.softmax is torch.softmax": same(
            SP.softmax(logits, dim=1), torch.softmax(logits, dim=1)
        ),
        "xlog1py(x, x) == x log1p(x)": same(SP.xlog1py(x, x), x * torch.log1p(x)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(special_identities())
