"""Transforms of one variable

From torch-tour core/08, Probability distributions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t08_distributions.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributions as D
from torch.distributions import transforms


def scalar_transforms(shift: float = 0.0, stretch: float = 2.0) -> dict[str, Any]:
    """Each scalar transform as a curve, with the log-Jacobian it reports.

    A transform is an invertible function that knows `log_abs_det_jacobian`,
    the term that keeps densities normalized when a variable is changed.
    `shift` and `stretch` parameterize the AffineTransform.
    """
    x = torch.linspace(-3, 3, 121)
    positive = torch.linspace(0.05, 3, 121)
    t = transforms
    cases: dict[str, tuple[transforms.Transform, torch.Tensor]] = {
        "identity_transform": (t.identity_transform, x),
        f"AffineTransform({shift}, {stretch})": (t.AffineTransform(shift, stretch), x),
        "ExpTransform()": (t.ExpTransform(), x),
        "SigmoidTransform()": (t.SigmoidTransform(), x),
        "TanhTransform()": (t.TanhTransform(), x),
        # A smooth map to the positive numbers that does not explode like exp.
        "SoftplusTransform()": (t.SoftplusTransform(), x),
        # Defined on the positive numbers only.
        "PowerTransform(2.0)": (t.PowerTransform(torch.tensor(2.0)), positive),
        # Any distribution's CDF maps its samples to uniform numbers.
        "CumulativeDistributionTransform(Normal(0, 1))": (
            t.CumulativeDistributionTransform(D.Normal(0.0, 1.0)),
            x,
        ),
        # tanh rounds to exactly 1.0 in float32 once its input passes about 9,
        # and the inverse of 1.0 is inf: with a large stretch the round trip
        # in the table breaks. Transforms take cache_size=1 to return the
        # remembered input instead of recomputing such an unstable inverse.
        "ComposeTransform([Affine, Tanh])": (
            t.ComposeTransform([t.AffineTransform(shift, stretch), t.TanhTransform()]),
            x,
        ),
        # .inv is itself a transform; here the logarithm.
        "ExpTransform().inv": (t.ExpTransform().inv, positive),
        # Not a bijection: two inputs share an output, so there is no Jacobian term.
        "AbsTransform()": (t.AbsTransform(), x),
    }
    curves, rows = {}, []
    for name, (transform, grid) in cases.items():
        y = transform(grid)
        log_det = (
            transform.log_abs_det_jacobian(grid, y)
            if transform.bijective
            else torch.full_like(grid, torch.nan)
        )
        curves[name] = {"x": grid, "y": y, "log|dy/dx|": log_det}
        rows.append(
            {
                "transform": name,
                "domain": repr(transform.domain),
                "codomain": repr(transform.codomain),
                "bijective": transform.bijective,
                "max |inv(y) - x|": float((transform.inv(y) - grid).abs().max())
                if transform.bijective
                else None,
            }
        )
    return {"curves": curves, "rows": rows}


if __name__ == "__main__":
    from pprint import pprint

    pprint(scalar_transforms())
