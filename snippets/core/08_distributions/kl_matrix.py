"""KL divergence between pairs of distributions

From torch-tour core/08, Probability distributions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t08_distributions.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.distributions as D
from torch.distributions.kl import kl_divergence


def kl_matrix(samples: int = 20000, seed: int = 0) -> dict[str, Any]:
    """`kl_divergence(p, q)` for every ordered pair of a few distributions.

    KL(p || q) is the expected extra log-likelihood p's samples have under p
    compared with q. It is not symmetric, it is infinite when p puts mass where
    q has none, and PyTorch only knows closed forms for registered pairs.
    """
    torch.manual_seed(seed)
    dists = {
        "Normal(0, 1)": D.Normal(0.0, 1.0),
        "Normal(1, 2)": D.Normal(1.0, 2.0),
        "Laplace(0, 1)": D.Laplace(0.0, 1.0),
        "Gumbel(0, 1)": D.Gumbel(0.0, 1.0),
        "Cauchy(0, 1)": D.Cauchy(0.0, 1.0),
        "Uniform(-1, 1)": D.Uniform(-1.0, 1.0),
        "Exponential(1)": D.Exponential(1.0),
        "Gamma(2, 1)": D.Gamma(2.0, 1.0),
        "Beta(2, 2)": D.Beta(2.0, 2.0),
    }
    matrix: list[list[float | None]] = []
    for p in dists.values():
        row: list[float | None] = []
        for q in dists.values():
            try:
                row.append(float(kl_divergence(p, q)))
            except NotImplementedError:
                # No closed form registered for this pair of types.
                row.append(None)
        matrix.append(row)

    # Any registered value can be checked by sampling: KL = E_p[log p - log q].
    p, q = dists["Normal(0, 1)"], dists["Normal(1, 2)"]
    x = p.sample((samples,))
    monte_carlo = (p.log_prob(x) - q.log_prob(x)).mean()
    return {
        "names": list(dists),
        "matrix": matrix,
        "facts": {
            "KL(Normal(0,1) || Normal(1,2)) closed form": round(float(kl_divergence(p, q)), 4),
            "the same by Monte Carlo": round(float(monte_carlo), 4),
            "KL(Normal(1,2) || Normal(0,1))  (not symmetric)": round(float(kl_divergence(q, p)), 4),
            "pairs without a registered formula": sum(v is None for row in matrix for v in row),
            "infinite entries (p has mass outside q's support)": sum(
                v == math.inf for row in matrix for v in row if v is not None
            ),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(kl_matrix())
