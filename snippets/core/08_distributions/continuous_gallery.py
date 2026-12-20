"""Gallery: continuous distributions on the real line

From torch-tour core/08, Probability distributions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t08_distributions.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.distributions as D
from torch.distributions import transforms
from torch.distributions.relaxed_bernoulli import LogitRelaxedBernoulli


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


def _describe(dist: D.Distribution) -> dict[str, Any]:
    """The facts worth knowing about any distribution object, as one table row."""
    return {
        "built as": repr(dist),
        "support": repr(dist.support),
        "batch_shape": tuple(dist.batch_shape),
        "event_shape": tuple(dist.event_shape),
        "has_rsample": dist.has_rsample,
        "exponential family": isinstance(dist, D.ExponentialFamily),
        "mean": _try(lambda: dist.mean),
        "variance": _try(lambda: dist.variance),
        "mode": _try(lambda: dist.mode),
        "entropy": _try(dist.entropy),
    }


def continuous_gallery(n: int = 2000, seed: int = 0) -> dict[str, dict[str, Any]]:
    """Build every univariate continuous distribution; return its density and `n` samples.

    The density comes from `log_prob` on a grid, the histogram from `sample`,
    so a panel where the two disagree would reveal a wrong parameterization.
    """
    # Distribution.sample takes no generator, so the global stream is seeded.
    torch.manual_seed(seed)
    t = torch.tensor
    pi = math.pi
    # (distribution, grid start, grid end): the grid stays strictly inside the
    # support because log_prob validates its argument and raises outside it.
    specs: list[tuple[D.Distribution, float, float]] = [
        # --- support: all real numbers ---
        (D.Normal(loc=0.0, scale=1.0), -4, 4),
        (D.Laplace(loc=0.0, scale=1.0), -6, 6),
        (D.Cauchy(loc=0.0, scale=1.0), -8, 8),
        (D.StudentT(df=3.0), -6, 6),
        (D.Gumbel(loc=0.0, scale=1.0), -3, 7),
        (LogitRelaxedBernoulli(temperature=t(0.5), probs=t(0.3)), -8, 8),
        # VonMises lives on the circle: angles in [-pi, pi).
        (D.VonMises(loc=0.5, concentration=2.0), -pi, pi - 1e-3),
        # --- support: an interval ---
        (D.Uniform(low=-1.0, high=2.0), -1, 2 - 1e-3),
        (D.Beta(concentration1=2.0, concentration0=5.0), 0.005, 0.995),
        (D.Kumaraswamy(concentration1=2.0, concentration0=5.0), 0.005, 0.995),
        (D.ContinuousBernoulli(probs=0.8), 0.005, 0.995),
        # A Bernoulli made continuous (Gumbel-softmax with two classes); low
        # temperature pushes mass to 0 and 1, so the ends are cut off.
        (D.RelaxedBernoulli(temperature=t(0.5), probs=t(0.3)), 0.03, 0.97),
        # --- support: positive numbers ---
        (D.Exponential(rate=1.5), 0.01, 4),
        (D.Gamma(concentration=3.0, rate=2.0), 0.01, 5),
        (D.Chi2(df=4.0), 0.01, 14),
        (D.InverseGamma(concentration=3.0, rate=2.0), 0.01, 4),
        (D.FisherSnedecor(df1=5.0, df2=10.0), 0.01, 5),
        (D.LogNormal(loc=0.0, scale=0.5), 0.01, 4),
        (D.Weibull(scale=1.0, concentration=1.5), 0.01, 3),
        (D.HalfNormal(scale=1.0), 0.0, 3.5),
        (D.HalfCauchy(scale=1.0), 0.0, 8),
        (D.Pareto(scale=1.0, alpha=3.0), 1.0, 4),
        (D.GeneralizedPareto(loc=0.0, scale=1.0, concentration=0.2), 0.0, 6),
        # --- built from other distributions (each has its own demo below) ---
        (
            D.MixtureSameFamily(
                D.Categorical(probs=t([0.3, 0.7])),
                D.Normal(loc=t([-2.0, 1.0]), scale=t([0.5, 1.0])),
            ),
            -4,
            4,
        ),
        (D.TransformedDistribution(D.Normal(0.0, 1.0), [transforms.TanhTransform()]), -0.99, 0.99),
    ]
    gallery = {}
    for dist, low, high in specs:
        x = torch.linspace(low, high, 200)
        gallery[type(dist).__name__] = {
            "kind": "density",
            "x": x,
            "density": dist.log_prob(x).exp(),
            "samples": dist.sample((n,)),
            "info": _describe(dist),
        }
    return gallery


if __name__ == "__main__":
    from pprint import pprint

    pprint(continuous_gallery())
