"""Counting: unique, bincount, histograms, bucketize

From torch-tour core/04, Elementwise math, broadcasting and reductions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t04_math_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def counting(bins: int = 5) -> dict[str, Any]:
    """Functions that answer "how many of each"."""
    labels = torch.tensor([3, 1, 3, 2, 3, 1])
    values, inverse, counts = torch.unique(labels, return_inverse=True, return_counts=True)
    runs = torch.tensor([1, 1, 2, 2, 2, 1])
    run_values, run_counts = torch.unique_consecutive(runs, return_counts=True)

    g = torch.Generator().manual_seed(0)
    samples = torch.randn(1000, generator=g)
    hist = torch.histogram(samples, bins=bins, range=(-3.0, 3.0))
    points = torch.rand(200, 2, generator=g)
    hist2d = torch.histogramdd(points, bins=[2, 3], range=[0.0, 1.0, 0.0, 1.0])

    edges = torch.tensor([1, 3, 5, 7, 9])
    queries = torch.tensor([0, 1, 4, 9, 10])
    return {
        # unique sorts its output. `inverse` maps every input element to its
        # position in the unique list: values[inverse] rebuilds the input.
        "unique(labels)": values,
        "inverse": inverse,
        "counts": counts,
        "values[inverse] == labels": torch.equal(values[inverse], labels),
        "unique(rows, dim=0)": torch.unique(torch.tensor([[1, 2], [3, 4], [1, 2]]), dim=0),
        # unique_consecutive only merges neighbours: a run-length encoding.
        "unique_consecutive([1, 1, 2, 2, 2, 1])": (run_values.tolist(), run_counts.tolist()),
        "count_nonzero(labels == 3)": torch.count_nonzero(labels == 3).item(),
        # bincount counts non-negative integers; index = value.
        "bincount(labels)": torch.bincount(labels),
        "bincount(labels, minlength=6)": torch.bincount(labels, minlength=6),
        # With weights it sums the weights per bin instead of counting.
        "bincount(labels, weights=0.5)": torch.bincount(labels, weights=torch.full((6,), 0.5)),
        # histc and histogram bin floats into equal-width bins; values outside
        # the range are ignored. histogram also returns the bin edges.
        "histc(samples, bins, -3, 3)": torch.histc(samples, bins=bins, min=-3, max=3),
        "histogram(...).hist": hist.hist,
        "histogram(...).bin_edges": hist.bin_edges,
        "histogram(density=True) integrates to": round(
            float(
                (
                    torch.histogram(samples, bins=bins, range=(-3.0, 3.0), density=True).hist
                    * (6.0 / bins)
                ).sum()
            ),
            4,
        ),
        # histogramdd bins points in several dimensions at once.
        "histogramdd(points, bins=[2, 3]).hist": hist2d.hist,
        # bucketize: which bin does each query fall in? It returns the index of
        # the first boundary >= the value (> with right=True).
        "bucketize(queries, [1, 3, 5, 7, 9])": torch.bucketize(queries, edges),
        "bucketize(..., right=True)": torch.bucketize(queries, edges, right=True),
        # searchsorted is the same search with the arguments swapped; it also
        # accepts one sorted row per query row.
        "searchsorted([1, 3, 5, 7, 9], queries)": torch.searchsorted(edges, queries),
        "searchsorted(..., side='right')": torch.searchsorted(edges, queries, side="right"),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(counting())
