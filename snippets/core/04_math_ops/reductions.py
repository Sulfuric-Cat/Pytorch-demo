"""Reductions: dim and keepdim

From torch-tour core/04, Elementwise math, broadcasting and reductions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t04_math_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch


def _reductions() -> dict[str, Callable[[torch.Tensor, int | None, bool], Any]]:
    """label -> function(x, dim, keepdim). `dim=None` means "over all elements"."""

    def over(fn: Callable[..., Any]) -> Callable[[torch.Tensor, int | None, bool], Any]:
        # Most reductions reduce everything when called without dim.
        return lambda x, dim, keep: fn(x) if dim is None else fn(x, dim=dim, keepdim=keep)

    def values_of(fn: Callable[..., Any]) -> Callable[[torch.Tensor, int | None, bool], Any]:
        # max, min, median and mode return (values, indices) when given a dim.
        return lambda x, dim, keep: fn(x) if dim is None else fn(x, dim=dim, keepdim=keep).values

    return {
        "sum": over(torch.sum),
        "mean": over(torch.mean),
        "prod": over(torch.prod),
        "std": over(torch.std),
        "var": over(torch.var),
        "amax": over(torch.amax),
        "amin": over(torch.amin),
        "max (values)": values_of(torch.max),
        "min (values)": values_of(torch.min),
        "argmax": over(torch.argmax),
        "argmin": over(torch.argmin),
        "median (values)": values_of(torch.median),
        "mode (values)": lambda x, dim, keep: (
            torch.mode(x.flatten()).values if dim is None else torch.mode(x, dim, keep).values
        ),
        "logsumexp": lambda x, dim, keep: torch.logsumexp(
            x, dim=(0, 1) if dim is None else dim, keepdim=keep
        ),
        "all (x > 0)": lambda x, dim, keep: over(torch.all)(x > 0, dim, keep),
        "any (x > 8)": lambda x, dim, keep: over(torch.any)(x > 8, dim, keep),
        "count_nonzero (x > 4)": lambda x, dim, keep: (
            torch.count_nonzero(x > 4) if dim is None else torch.count_nonzero(x > 4, dim=dim)
        ),
        "quantile(q=0.5)": lambda x, dim, keep: (
            torch.quantile(x, 0.5) if dim is None else torch.quantile(x, 0.5, dim=dim, keepdim=keep)
        ),
    }


def reductions(dim: int | None = 0, keepdim: bool = False) -> dict[str, Any]:
    """Every reduction on one small matrix, along a chosen dimension.

    `dim` names the dimension that disappears. With `keepdim=True` it stays as
    size 1, so the result still broadcasts against the input (to centre rows,
    to normalise columns) without an unsqueeze.
    """
    x = torch.tensor([[1.0, 2.0, 9.0, 4.0], [5.0, 2.0, 3.0, 8.0], [5.0, 6.0, 7.0, 4.0]])

    def flat(t: torch.Tensor) -> list[Any]:
        # Rounded for display; indices and booleans are left as they are.
        values = t.flatten().tolist()
        return [round(v, 3) if isinstance(v, float) else v for v in values]

    rows = []
    for name, reduce in _reductions().items():
        result = reduce(x, dim, keepdim)
        rows.append(
            {"reduction": name, "result shape": tuple(result.shape), "result": flat(result)}
        )
    # Several reductions return more than one tensor.
    low, high = torch.aminmax(x) if dim is None else torch.aminmax(x, dim=dim, keepdim=keepdim)
    pairs = {"aminmax -> (min, max)": (low, high)}
    if dim is not None:
        best = torch.max(x, dim=dim, keepdim=keepdim)
        pairs["max(dim) -> (values, indices)"] = (best.values, best.indices)
        pairs["std_mean(dim) -> (std, mean)"] = torch.std_mean(x, dim=dim, keepdim=keepdim)
        pairs["var_mean(dim) -> (var, mean)"] = torch.var_mean(x, dim=dim, keepdim=keepdim)
    for name, (first, second) in pairs.items():
        rows.append(
            {
                "reduction": name,
                "result shape": f"{tuple(first.shape)} twice",
                "result": [flat(first), flat(second)],
            }
        )
    # What keepdim buys: subtracting the mean along either dim just works.
    centred = x - x.mean(dim=1, keepdim=True)
    return {
        "x": x,
        "dim": dim,
        "keepdim": keepdim,
        "table": rows,
        "sum over dim 0": x.sum(dim=0),
        "sum over dim 1": x.sum(dim=1),
        "x - x.mean(dim=1, keepdim=True) has row sums": centred.sum(dim=1).tolist(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(reductions())
