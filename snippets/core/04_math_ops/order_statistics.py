"""Sorting and order statistics

From torch-tour core/04, Elementwise math, broadcasting and reductions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t04_math_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def order_statistics(k: int = 2, descending: bool = False) -> dict[str, Any]:
    """sort, argsort, topk, kthvalue, quantile and mode on one vector."""
    x = torch.tensor([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0])
    ordered = torch.sort(x, descending=descending, stable=True)
    top = torch.topk(x, k)
    bottom = torch.topk(x, k, largest=False)
    kth = torch.kthvalue(x, k)
    table = torch.tensor([[3, 1], [1, 2], [2, 0]])
    return {
        "x": x,
        # sort returns the sorted values and where each came from. stable=True
        # keeps equal elements in their original order (the two 1s here).
        "sort(x).values": ordered.values,
        "sort(x).indices": ordered.indices,
        "argsort(x) is sort(x).indices": torch.equal(
            torch.argsort(x, descending=descending, stable=True), ordered.indices
        ),
        # topk is cheaper than a full sort when k is small, and returns the
        # result sorted, largest first.
        f"topk(x, {k}).values": top.values,
        f"topk(x, {k}).indices": top.indices,
        f"topk(x, {k}, largest=False).values": bottom.values,
        # kthvalue counts from the smallest, starting at 1.
        f"kthvalue(x, {k})": (kth.values.item(), kth.indices.item()),
        # quantile interpolates between neighbours; the mode says how.
        "quantile(x, 0.4) by interpolation": {
            mode: torch.quantile(x, 0.4, interpolation=mode).item()
            for mode in ("linear", "lower", "higher", "nearest", "midpoint")
        },
        "quantile(x, [0.25, 0.5, 0.75])": torch.quantile(x, torch.tensor([0.25, 0.5, 0.75])),
        # mode is the most frequent value (the smallest one on ties).
        "mode(x)": torch.mode(x).values.item(),
        # msort sorts each column of a matrix: sort along dim 0.
        "msort([[3, 1], [1, 2], [2, 0]])": torch.msort(table),
        "msort equals sort(dim=0).values": torch.equal(
            torch.msort(table), torch.sort(table, dim=0).values
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(order_statistics())
