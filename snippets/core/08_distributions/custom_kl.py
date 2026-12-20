"""register_kl: teaching kl_divergence a new pair

From torch-tour core/08, Probability distributions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t08_distributions.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.distributions as D
from torch.distributions.kl import kl_divergence, register_kl


class FoldedNormal(D.HalfNormal):
    """A HalfNormal under another name.

    The custom-KL demo registers a formula for this subclass, so that lookups
    for the built-in classes stay exactly as PyTorch ships them.
    """


def custom_kl(scale: float = 1.0, rate: float = 1.5, samples: int = 50000) -> dict[str, Any]:
    """Register a closed-form KL(FoldedNormal || Exponential) and check it by sampling."""
    torch.manual_seed(0)
    p, q = FoldedNormal(scale), D.Exponential(rate)

    try:
        kl_divergence(D.HalfNormal(scale), q)
        builtin = "implemented"
    except NotImplementedError as err:
        builtin = "NotImplementedError: " + str(err)

    # The decorator stores the function in a registry keyed by the two types.
    # Registering the same pair again replaces the entry, so re-running is safe.
    @register_kl(FoldedNormal, D.Exponential)
    def _kl_foldednormal_exponential(p: FoldedNormal, q: D.Exponential) -> torch.Tensor:
        # KL = -H(p) - E_p[log q(x)], with E_p[x] = scale * sqrt(2 / pi).
        return -p.entropy() - q.rate.log() + q.rate * p.scale * math.sqrt(2 / math.pi)

    x = p.sample((samples,))
    monte_carlo = (p.log_prob(x) - q.log_prob(x)).mean()
    return {
        "kl_divergence(HalfNormal, Exponential)": builtin,
        "kl_divergence(FoldedNormal, Exponential) after register_kl": round(
            float(kl_divergence(p, q)), 4
        ),
        "Monte Carlo estimate": round(float(monte_carlo), 4),
        # Lookup uses the most specific registered pair of (super)classes, so
        # the subclass still finds the built-in HalfNormal/HalfNormal formula.
        "kl_divergence(FoldedNormal(1), HalfNormal(2))": round(
            float(kl_divergence(FoldedNormal(1.0), D.HalfNormal(2.0))), 4
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(custom_kl())
