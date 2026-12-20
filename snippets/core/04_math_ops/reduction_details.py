"""Reduction details: ties, empty tensors, std correction

From torch-tour core/04, Elementwise math, broadcasting and reductions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t04_math_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def reduction_details() -> dict[str, Any]:
    """Small print that decides whether a reduction does what you meant."""
    tied = torch.tensor([1.0, 3.0, 3.0, 2.0], requires_grad=True)
    (grad_amax,) = torch.autograd.grad(torch.amax(tied), tied)
    (grad_max_dim,) = torch.autograd.grad(torch.max(tied, dim=0).values, tied)

    even = torch.tensor([1.0, 2.0, 3.0, 4.0])
    empty = torch.tensor([])
    big = torch.tensor([1000.0, 1000.0])
    a, b = torch.tensor([0.0, 0.0, 0.0]), torch.tensor([1.0, 2.0, 2.0])
    return {
        # amax shares the gradient among tied maxima; max(dim=...) gives all of
        # it to the one index it reports.
        "grad of amax([1, 3, 3, 2])": grad_amax.tolist(),
        "grad of max([1, 3, 3, 2], dim=0).values": grad_max_dim.tolist(),
        # median returns an element of the input: for an even count the lower
        # of the two middle ones, not their average as NumPy does.
        "median([1, 2, 3, 4])": torch.median(even).item(),
        "quantile([1, 2, 3, 4], 0.5)": torch.quantile(even, 0.5).item(),
        # std and var divide by n - 1 by default (the sample estimate).
        "std([1, 2, 3, 4])": round(torch.std(even).item(), 4),
        "std(..., correction=0)": round(torch.std(even, correction=0).item(), 4),
        # Reductions of nothing return the identity of their operation.
        "sum([])": empty.sum().item(),
        "prod([])": empty.prod().item(),
        "all([])": empty.all().item(),
        "any([])": empty.any().item(),
        "mean([])": empty.mean().item(),
        # logsumexp is log(sum(exp(x))) computed without overflowing.
        "logsumexp([1000, 1000])": torch.logsumexp(big, dim=0).item(),
        "log(sum(exp([1000, 1000])))": big.exp().sum().log().item(),
        # dist is the p-norm of a difference in one call.
        "dist(a, b)  (p=2)": torch.dist(a, b).item(),
        "dist(a, b, p=1)": torch.dist(a, b, p=1).item(),
        # Several dims can be reduced at once.
        "ones(2, 3, 4).sum(dim=(0, 2)).shape": tuple(torch.ones(2, 3, 4).sum(dim=(0, 2)).shape),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(reduction_details())
