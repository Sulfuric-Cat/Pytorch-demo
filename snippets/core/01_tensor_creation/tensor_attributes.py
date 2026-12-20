"""Shape, size and the other tensor attributes

From torch-tour core/01, Tensor creation, dtypes and devices. Runs on its own; needs torch.

Generated from src/torch_tour/core/t01_tensor_creation.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def tensor_attributes(rows: int = 3, cols: int = 4) -> dict[str, Any]:
    """Everything a tensor knows about itself."""
    t = torch.arange(rows * cols, dtype=torch.float32).reshape(rows, cols)
    size = t.shape  # the same object as t.size()
    return {
        "is_tensor(t)": torch.is_tensor(t),
        "t.shape": tuple(size),
        "type(t.shape)": type(size).__name__,
        "isinstance(t.shape, tuple)": isinstance(size, tuple),  # torch.Size is a tuple subclass
        "t.shape.numel()": size.numel(),
        "t.ndim": t.ndim,
        "torch.numel(t)": torch.numel(t),
        "t.element_size()": t.element_size(),
        "t.nbytes": t.nbytes,
        "t.dtype": _name(t.dtype),
        "t.device": str(t.device),
        "t.layout": str(t.layout),  # torch.strided for dense tensors; sparse layouts are in core/10
        "t.requires_grad": t.requires_grad,
        "t.is_leaf": t.is_leaf,
        "len(t)": len(t),  # size of the first dimension only
        "t[0].shape": tuple(t[0].shape),
        # A 0-dimensional tensor has the empty shape.
        "scalar.shape": tuple(torch.tensor(3.14).shape),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(tensor_attributes())
