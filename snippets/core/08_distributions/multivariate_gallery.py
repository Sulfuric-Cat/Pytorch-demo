"""Gallery: multivariate distributions

From torch-tour core/08, Probability distributions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t08_distributions.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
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


def multivariate_gallery(n: int = 1000, seed: int = 0) -> dict[str, dict[str, Any]]:
    """Samples of every distribution whose events are vectors or matrices.

    Vector events are shown through two of their coordinates, count vectors
    through their average, matrix events through two of their entries.
    """
    torch.manual_seed(seed)
    t = torch.tensor
    probs = t([0.2, 0.3, 0.5])
    gallery: dict[str, dict[str, Any]] = {}

    def scatter(dist: D.Distribution, pick, labels: tuple[str, str]) -> None:
        gallery[type(dist).__name__] = {
            "kind": "scatter",
            "points": pick(dist.sample((n,))),
            "labels": labels,
            "info": _describe(dist),
        }

    def bars(dist: D.Distribution) -> None:
        gallery[type(dist).__name__] = {
            "kind": "bars",
            "expected": dist.mean,
            "observed": dist.sample((n,)).float().mean(dim=0),
            "info": _describe(dist),
        }

    first_two = lambda s: s[:, :2]  # noqa: E731
    cov = t([[1.0, 0.8], [0.8, 1.0]])
    scatter(D.MultivariateNormal(torch.zeros(2), covariance_matrix=cov), first_two, ("x0", "x1"))
    # Covariance = cov_factor @ cov_factor.T + diag(cov_diag): cheap in high
    # dimensions because only the low-rank factor is stored and inverted.
    scatter(
        D.LowRankMultivariateNormal(
            torch.zeros(2), cov_factor=t([[1.0], [-1.0]]), cov_diag=t([0.05, 0.05])
        ),
        first_two,
        ("x0", "x1"),
    )
    # Independent turns batch dimensions into event dimensions: two
    # independent normals become one 2-D event with a single log_prob.
    scatter(D.Independent(D.Normal(t([0.0, 0.0]), t([1.0, 0.3])), 1), first_two, ("x0", "x1"))
    # Points on the probability simplex: p0 + p1 + p2 = 1, so two coordinates show all.
    scatter(D.Dirichlet(concentration=t([2.0, 3.0, 5.0])), first_two, ("p0", "p1"))
    scatter(D.LogisticNormal(loc=torch.zeros(2), scale=torch.ones(2)), first_two, ("p0", "p1"))
    # Gumbel-softmax: a differentiable stand-in for one-hot samples.
    scatter(D.RelaxedOneHotCategorical(temperature=t(0.5), probs=probs), first_two, ("p0", "p1"))
    # Random positive-definite 2x2 matrices. In torch 2.15 Wishart.rsample warns
    # "Singular sample detected." on every call (its first singularity check
    # is inverted) and redraws; the samples are valid, so the warning is muted.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        scatter(
            D.Wishart(df=5.0, covariance_matrix=torch.eye(2)),
            lambda s: torch.stack([s[:, 0, 0], s[:, 0, 1]], dim=1),
            ("S[0,0]", "S[0,1]"),
        )

    # LKJCholesky samples the Cholesky factor L of a random correlation matrix.
    def correlations(factors: torch.Tensor) -> torch.Tensor:
        corr = factors @ factors.mT
        return torch.stack([corr[:, 0, 1], corr[:, 0, 2]], dim=1)

    scatter(D.LKJCholesky(dim=3, concentration=2.0), correlations, ("corr[0,1]", "corr[0,2]"))

    bars(D.Multinomial(total_count=10, probs=probs))
    bars(D.OneHotCategorical(probs=probs))
    # Same samples as OneHotCategorical, but rsample() passes gradients to
    # probs as if the sample had been probs itself (the straight-through trick).
    bars(D.OneHotCategoricalStraightThrough(probs=probs))
    return gallery


if __name__ == "__main__":
    from pprint import pprint

    pprint(multivariate_gallery())
