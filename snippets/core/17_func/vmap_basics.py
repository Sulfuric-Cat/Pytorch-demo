"""vmap: write the function for one sample

From torch-tour core/17, torch.func transforms. Runs on its own; needs torch.

Generated from src/torch_tour/core/t17_func.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.func import vmap


def vmap_basics() -> list[dict[str, Any]]:
    """`in_dims`, `out_dims`, nesting and `chunk_size`, as input and output shapes.

    vmap adds a batch dimension to every operation inside the function, so the
    loop runs in C instead of Python. The function itself never sees the batch.
    """
    a = torch.arange(6.0).reshape(2, 3)
    x = torch.arange(3.0)
    y = torch.ones(4)
    rows = []

    def show(call: str, result: torch.Tensor, why: str) -> None:
        rows.append({"call": call, "output shape": tuple(result.shape), "meaning": why})

    show("vmap(torch.dot)(A, A)", vmap(torch.dot)(a, a), "dot of each row with itself")
    # None in in_dims: that argument is not batched, every call gets all of it.
    show(
        "vmap(f, in_dims=(0, None))(A, x)",
        vmap(lambda row, vec: row * vec.sum(), in_dims=(0, None))(a, x),
        "A is mapped over, x is shared",
    )
    show(
        "vmap(f, in_dims=1)(A)",
        vmap(lambda col: col * 2, in_dims=1)(a),
        "map over columns; the batch comes out in front",
    )
    show(
        "vmap(f, in_dims=1, out_dims=1)(A)",
        vmap(lambda col: col * 2, in_dims=1, out_dims=1)(a),
        "out_dims puts the batch back where it was",
    )
    outer = vmap(vmap(torch.mul, in_dims=(None, 0)), in_dims=(0, None))
    show("vmap(vmap(mul, (None, 0)), (0, None))(x, y)", outer(x, y), "outer product by nesting")
    # chunk_size trades speed for memory: the batch is processed in pieces.
    show(
        "vmap(f, chunk_size=1)(A)",
        vmap(lambda row: row.sum(), chunk_size=1)(a),
        "same result, one sample at a time",
    )
    # Inputs may be nested containers; in_dims mirrors their structure.
    show(
        "vmap(f, in_dims=({'a': 0, 'b': None},))(dict)",
        vmap(lambda d: d["a"] * d["b"], in_dims=({"a": 0, "b": None},))({"a": a, "b": x}),
        "dict input, only 'a' batched",
    )
    rows.append(
        {
            "call": "torch.vmap is torch.func.vmap",
            "output shape": None,
            "meaning": str(torch.vmap is vmap),
        }
    )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(vmap_basics())
