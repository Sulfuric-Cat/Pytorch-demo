"""Reducing over segments

From torch-tour core/03, Indexing, joining and mutating. Runs on its own; needs torch.

Generated from src/torch_tour/core/t03_indexing.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def segment_sums() -> dict[str, Any]:
    """Three ways to reduce groups of elements: scatter_reduce, index_reduce, segment_reduce."""
    data = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    group = torch.tensor([0, 0, 1, 1, 1, 2])  # which group each element belongs to
    zeros = torch.zeros(3)
    return {
        "data": data,
        "group of each element": group,
        # Any order of groups works with scatter_reduce: it routes by index.
        "scatter_reduce 'sum'": torch.scatter_reduce(zeros, 0, group, data, reduce="sum"),
        "scatter_reduce 'mean' (include_self=False)": torch.scatter_reduce(
            zeros, 0, group, data, reduce="mean", include_self=False
        ),
        "scatter_reduce 'amax' (include_self=False)": torch.scatter_reduce(
            zeros, 0, group, data, reduce="amax", include_self=False
        ),
        "index_reduce 'amin' (include_self=False)": torch.index_reduce(
            zeros, 0, group, data, "amin", include_self=False
        ),
        # segment_reduce wants consecutive runs, given by their lengths. That is
        # the layout of ragged batches: a flat value tensor plus a lengths tensor.
        "segment_reduce(data, 'sum', lengths=[2, 3, 1])": torch.segment_reduce(
            data, "sum", lengths=torch.tensor([2, 3, 1])
        ),
        "segment_reduce(data, 'max', lengths=[2, 3, 1])": torch.segment_reduce(
            data, "max", lengths=torch.tensor([2, 3, 1])
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(segment_sums())
