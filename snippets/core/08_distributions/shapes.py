"""batch_shape, event_shape and Independent

From torch-tour core/08, Probability distributions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t08_distributions.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributions as D


def shapes(batch: int = 3, event: int = 2, draws: int = 5) -> list[dict[str, Any]]:
    """How the shape of the parameters splits into batch and event dimensions.

    A sample has shape sample_shape + batch_shape + event_shape, and `log_prob`
    returns one number per batch element, summing over the event dimensions.
    Getting this wrong silently sums or broadcasts a loss the wrong way.
    """
    loc, scale = torch.zeros(batch, event), torch.ones(batch, event)
    normal = D.Normal(loc, scale)
    cases = {
        # Every element is its own 1-D distribution.
        "Normal(zeros(b, e), ones(b, e))": normal,
        # The last batch dimension becomes one e-dimensional event.
        "Independent(Normal(...), 1)": D.Independent(normal, 1),
        "Independent(Normal(...), 2)": D.Independent(normal, 2),
        "MultivariateNormal(zeros(b, e), eye(e))": D.MultivariateNormal(loc, torch.eye(event)),
        # expand adds batch dimensions without copying parameters.
        "Normal(0., 1.).expand((b, e))": D.Normal(0.0, 1.0).expand((batch, event)),
        "Categorical(probs of shape (b, e))": D.Categorical(probs=scale),
        # The same choice written as a one-hot vector is an event of size e.
        "OneHotCategorical(probs of shape (b, e))": D.OneHotCategorical(probs=scale),
        "Dirichlet(ones(b, e))": D.Dirichlet(scale),
    }
    rows = []
    for name, dist in cases.items():
        sample = dist.sample((draws,))
        rows.append(
            {
                "distribution": name,
                "batch_shape": tuple(dist.batch_shape),
                "event_shape": tuple(dist.event_shape),
                f"sample(({draws},)).shape": tuple(sample.shape),
                "log_prob(sample).shape": tuple(dist.log_prob(sample).shape),
            }
        )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(shapes())
