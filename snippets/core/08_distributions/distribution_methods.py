"""One distribution, every method

From torch-tour core/08, Probability distributions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t08_distributions.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributions as D


def _try(compute) -> Any:
    """Value of a distribution property, or "n/a" where the class does not define it."""
    try:
        value = compute()
    except NotImplementedError:
        return "n/a"
    if isinstance(value, torch.Tensor):
        value = value.detach()
        return round(value.item(), 4) if value.numel() == 1 else value
    return value


def distribution_methods(
    family: str = "Normal", loc: float = 0.0, scale: float = 1.0
) -> dict[str, Any]:
    """What a `Distribution` object can compute: density, CDF, quantiles and summaries.

    `loc` and `scale` are the two parameters of the chosen location-scale family.
    """
    families = {
        "Normal": D.Normal,
        "Laplace": D.Laplace,
        "Cauchy": D.Cauchy,
        "Gumbel": D.Gumbel,
        "LogNormal": D.LogNormal,
    }
    dist = families[family](loc, scale)
    # icdf is the quantile function: it turns uniform numbers into samples and
    # gives a plotting range that always covers the bulk of the distribution.
    p = torch.linspace(0.005, 0.995, 199)
    quantiles = dist.icdf(p)
    x = torch.linspace(float(quantiles[0]), float(quantiles[-1]), 200)
    q = torch.tensor([0.025, 0.5, 0.975])

    coin = D.Categorical(probs=torch.tensor([0.5, 0.25, 0.25]))
    return {
        "x": x,
        "pdf = exp(log_prob(x))": dist.log_prob(x).exp(),
        "cdf(x)": dist.cdf(x),
        "p": p,
        "icdf(p)": quantiles,
        "facts": {
            "distribution": repr(dist),
            "support": repr(dist.support),
            "arg_constraints": {k: repr(v) for k, v in dist.arg_constraints.items()},
            "mean": _try(lambda: dist.mean),
            "mode": _try(lambda: dist.mode),
            "variance": _try(lambda: dist.variance),
            "stddev": _try(lambda: dist.stddev),
            "entropy() in nats": _try(dist.entropy),
            # exp(entropy): the width of a uniform distribution as uncertain.
            "perplexity()": _try(dist.perplexity),
            "icdf([0.025, 0.5, 0.975])": dist.icdf(q),
            "cdf(icdf(q)) returns q": bool(torch.allclose(dist.cdf(dist.icdf(q)), q, atol=1e-5)),
            # Discrete distributions with finite support can list every outcome,
            # which gives exact expectations instead of sampled ones.
            "Categorical([.5, .25, .25]).enumerate_support()": coin.enumerate_support(),
            "its entropy(), perplexity()": (
                round(coin.entropy().item(), 4),
                round(coin.perplexity().item(), 4),
            ),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(distribution_methods())
