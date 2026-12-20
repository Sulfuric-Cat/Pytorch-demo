"""TransformedDistribution: pushing a density through a transform

From torch-tour core/08, Probability distributions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t08_distributions.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributions as D
from torch.distributions import transforms


def transformed_distribution(loc: float = 0.0, scale: float = 0.5) -> dict[str, Any]:
    """Build new distributions from a base distribution and a list of transforms.

    Sampling applies the transforms; `log_prob` inverts them and subtracts the
    log-Jacobian. Normal + exp must therefore reproduce LogNormal exactly.
    """
    base = D.Normal(loc, scale)
    exp_of_normal = D.TransformedDistribution(base, [transforms.ExpTransform()])
    reference = D.LogNormal(loc, scale)
    y = torch.linspace(0.02, 5, 200)

    # A tanh-squashed normal: the action distribution of many RL policies,
    # which need samples (and gradients) inside (-1, 1).
    squashed = D.TransformedDistribution(base, [transforms.TanhTransform()])
    u = torch.linspace(-0.995, 0.995, 200)

    # The docs' example: a logistic distribution from uniform noise.
    logistic = D.TransformedDistribution(
        D.Uniform(0.0, 1.0),
        [transforms.SigmoidTransform().inv, transforms.AffineTransform(loc, scale)],
    )
    z = torch.linspace(loc - 8 * scale, loc + 8 * scale, 200)

    # The change-of-variables rule written out by hand for one point.
    point = torch.tensor(1.7)
    by_hand = base.log_prob(point.log()) - point.log()
    return {
        "curves": {
            "exp(Normal): TransformedDistribution": {"x": y, "y": exp_of_normal.log_prob(y).exp()},
            "LogNormal (built in)": {"x": y, "y": reference.log_prob(y).exp()},
            "tanh(Normal)": {"x": u, "y": squashed.log_prob(u).exp()},
            "Logistic = affine(logit(Uniform))": {"x": z, "y": logistic.log_prob(z).exp()},
        },
        "facts": {
            "max |log_prob difference| to LogNormal": float(
                (exp_of_normal.log_prob(y) - reference.log_prob(y)).abs().max()
            ),
            "log_prob(1.7)": round(float(exp_of_normal.log_prob(point)), 5),
            "base.log_prob(log 1.7) - log 1.7": round(float(by_hand), 5),
            "support of exp(Normal)": repr(exp_of_normal.support),
            "support of tanh(Normal)": repr(squashed.support),
            "has_rsample (inherited from the base)": squashed.has_rsample,
            # cdf and icdf are pushed through monotone transforms too.
            "logistic.cdf(loc)": round(float(logistic.cdf(torch.tensor(loc))), 4),
            "logistic.icdf(0.5) == loc": bool(
                torch.isclose(logistic.icdf(torch.tensor(0.5)), torch.tensor(loc), atol=1e-5)
            ),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(transformed_distribution())
