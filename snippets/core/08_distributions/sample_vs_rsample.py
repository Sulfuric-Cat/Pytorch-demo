"""sample versus rsample: gradients through randomness

From torch-tour core/08, Probability distributions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t08_distributions.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributions as D


def sample_vs_rsample(
    mu: float = 1.0, sigma: float = 1.0, n: int = 100, replicas: int = 500, seed: int = 0
) -> dict[str, Any]:
    """Estimate d/dmu of E[x**2] for x ~ Normal(mu, sigma) in two ways.

    The exact answer is 2*mu. `rsample` writes the sample as mu + sigma * eps,
    so autograd differentiates through it (the reparameterization trick).
    `sample` is detached; the fallback is the score-function (REINFORCE)
    estimator, which only needs `log_prob` but is much noisier.
    """
    torch.manual_seed(seed)
    f = lambda x: x**2  # noqa: E731

    # A batch of `replicas` identical parameters: one backward pass then gives
    # `replicas` independent gradient estimates, enough to see their spread.
    loc = torch.full((replicas,), mu, requires_grad=True)
    scale = torch.full((replicas,), sigma)
    dist = D.Normal(loc, scale)

    x = dist.rsample((n,))
    f(x).mean(dim=0).sum().backward()
    pathwise = loc.grad.clone()

    loc.grad = None
    y = dist.sample((n,))
    # d/dmu E[f(x)] = E[f(x) * d/dmu log p(x)]: multiply by log_prob and
    # differentiate that surrogate instead.
    (f(y) * dist.log_prob(y)).mean(dim=0).sum().backward()
    score = loc.grad.clone()

    return {
        "estimates": {"rsample (pathwise)": pathwise, "sample + log_prob (score function)": score},
        "facts": {
            "exact gradient 2 * mu": 2 * mu,
            "rsample: mean of estimates": round(pathwise.mean().item(), 3),
            "rsample: std of estimates": round(pathwise.std().item(), 3),
            "score function: mean of estimates": round(score.mean().item(), 3),
            "score function: std of estimates": round(score.std().item(), 3),
            "rsample(...).requires_grad": x.requires_grad,
            "sample(...).requires_grad": y.requires_grad,
            "Normal.has_rsample": D.Normal.has_rsample,
            # No reparameterization exists for a discrete outcome...
            "Bernoulli.has_rsample": D.Bernoulli.has_rsample,
            # ...so the relaxed and straight-through classes exist.
            "RelaxedBernoulli.has_rsample": D.RelaxedBernoulli.has_rsample,
            "OneHotCategoricalStraightThrough.has_rsample": (
                D.OneHotCategoricalStraightThrough.has_rsample
            ),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(sample_vs_rsample())
