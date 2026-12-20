"""Strides: how a shape is laid over the flat buffer

From torch-tour core/02, Storage, views, strides and memory layout. Runs on its own; needs torch.

Generated from src/torch_tour/core/t02_memory_layout.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def _positions(t: torch.Tensor) -> torch.Tensor:
    """Storage index of every element of `t`, computed from its header alone."""
    # element [i, j, ...] lives at  offset + i * stride[0] + j * stride[1] + ...
    position = torch.full(tuple(t.shape), t.storage_offset(), dtype=torch.int64)
    for dim, (size, stride) in enumerate(zip(t.shape, t.stride(), strict=True)):
        steps = torch.arange(size) * stride
        # Reshape so that `steps` runs along dimension `dim` and broadcasts over the rest.
        position += steps.reshape([-1 if d == dim else 1 for d in range(t.ndim)])
    return position


def stride_map(rows: int = 3, cols: int = 4, view: str = "transpose") -> dict[str, Any]:
    """Where each element of a view sits in the 1-D storage.

    The stride of a dimension is how many storage slots to skip when that index
    grows by one. A view never moves data: it only changes these numbers.
    """
    # The base holds 0..n-1 in order, so each value is also its storage position.
    # That lets the formula below be checked against the values themselves.
    base = torch.arange(rows * cols).reshape(rows, cols)
    views = {
        "original": base,
        "transpose": base.T,
        "slice with step": base[:, ::2],
        "one row": base[rows - 1],
        "one column": base[:, 1],
        "diagonal": base.diagonal(),
        # expand repeats a column by giving its dimension stride 0: every index
        # along that dimension lands on the same slot.
        "expand a column": base[:, :1].expand(rows, cols),
    }
    if view not in views:
        raise ValueError(f"view must be one of {list(views)}")
    v = views[view]
    return {
        "view": view,
        "storage": base.reshape(-1),
        "shape": tuple(v.shape),
        "stride": v.stride(),
        "storage_offset": v.storage_offset(),
        "positions": _positions(v),
        "values": v,
        "is_contiguous": v.is_contiguous(),
        "choices": list(views),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(stride_map())
