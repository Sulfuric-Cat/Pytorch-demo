"""Statistics, distances and number theory

From torch-tour core/04, Elementwise math, broadcasting and reductions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t04_math_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def statistics_and_distances() -> dict[str, Any]:
    """The remaining "Other Operations": cov, corrcoef, cdist, cross, renorm, gcd, lcm, atleast_nd."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(200, generator=g)
    noise = torch.randn(200, generator=g)
    # cov and corrcoef expect one *row* per variable and one column per
    # observation, the transpose of the usual (samples, features) layout.
    variables = torch.stack([x, 2 * x + 0.5 * noise, noise])
    covariance = torch.cov(variables)
    correlation = torch.corrcoef(variables)

    points = torch.tensor([[0.0, 0.0], [3.0, 4.0]])
    centers = torch.tensor([[0.0, 0.0], [6.0, 8.0], [3.0, 0.0]])
    rows = torch.tensor([[3.0, 4.0], [0.3, 0.4]])
    return {
        "cov(variables).shape": tuple(covariance.shape),
        "cov diagonal (the variances)": covariance.diagonal(),
        "corrcoef(variables)": correlation,
        "cov(variables, correction=0)[0, 0] is the biased variance": torch.isclose(
            torch.cov(variables, correction=0)[0, 0], x.var(correction=0)
        ).item(),
        # cdist: all pairwise distances between two sets of points, (n, m).
        "cdist(points, centers)": torch.cdist(points, centers),
        "cdist(points, centers, p=1)": torch.cdist(points, centers, p=1),
        # cross product of 3-vectors; pass dim, the default without it is deprecated.
        "cross([1, 0, 0], [0, 1, 0], dim=-1)": torch.cross(
            torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 1.0, 0.0]), dim=-1
        ),
        # renorm rescales the slices along `dim` whose p-norm exceeds maxnorm
        # and leaves the others alone: the max-norm constraint on embeddings.
        "renorm(rows, p=2, dim=0, maxnorm=1)": torch.renorm(rows, p=2, dim=0, maxnorm=1.0),
        # Integer helpers, elementwise.
        "gcd([12, 18], [8, 27])": torch.gcd(torch.tensor([12, 18]), torch.tensor([8, 27])),
        "lcm([4, 6], [6, 8])": torch.lcm(torch.tensor([4, 6]), torch.tensor([6, 8])),
        # atleast_nd adds leading (and for 3d, trailing) dims until the rank is reached.
        "atleast_1d(scalar).shape": tuple(torch.atleast_1d(torch.tensor(1.0)).shape),
        "atleast_2d(ones(3)).shape": tuple(torch.atleast_2d(torch.ones(3)).shape),
        "atleast_3d(ones(3)).shape": tuple(torch.atleast_3d(torch.ones(3)).shape),
        "atleast_3d(ones(2, 3)).shape": tuple(torch.atleast_3d(torch.ones(2, 3)).shape),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(statistics_and_distances())
