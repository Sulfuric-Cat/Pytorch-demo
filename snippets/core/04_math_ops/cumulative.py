"""Cumulative operations and differences

From torch-tour core/04, Elementwise math, broadcasting and reductions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t04_math_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import torch


def cumulative(steps: int = 60, seed: int = 0) -> dict[str, torch.Tensor]:
    """Running sums, products and extremes along a dimension, on a random walk.

    Each output has the shape of its input: element i summarises elements 0..i.
    """
    g = torch.Generator().manual_seed(seed)
    step = torch.randn(steps, generator=g)
    walk = torch.cumsum(step, dim=0)
    growth = 1 + 0.02 * step
    return {
        "step": step,
        # cumsum integrates the steps into a path; diff undoes it.
        "cumsum(step)": walk,
        "diff(walk, prepend=0)": torch.diff(walk, prepend=torch.zeros(1)),
        # The running maximum and minimum: the envelope of the path so far.
        "cummax(walk).values": torch.cummax(walk, dim=0).values,
        "cummin(walk).values": torch.cummin(walk, dim=0).values,
        # The index of the record holder, constant between records.
        "cummax(walk).indices": torch.cummax(walk, dim=0).indices,
        # cumprod compounds per-step growth factors.
        "cumprod(1 + 0.02 * step)": torch.cumprod(growth, dim=0),
        # logcumsumexp is cumsum for probabilities kept in log space.
        "logcumsumexp(step)": torch.logcumsumexp(step, dim=0),
        "log(cumsum(exp(step)))": torch.log(torch.cumsum(torch.exp(step), dim=0)),
        # diff of order 2 is the discrete second derivative.
        "diff(walk, n=2)": torch.diff(walk, n=2),
        # gradient estimates the derivative with central differences and keeps
        # the length (one-sided at the two ends).
        "gradient(walk)": torch.gradient(walk)[0],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(cumulative())
