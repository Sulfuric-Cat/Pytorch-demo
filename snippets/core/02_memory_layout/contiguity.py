"""Contiguous or not

From torch-tour core/02, Storage, views, strides and memory layout. Runs on its own; needs torch.

Generated from src/torch_tour/core/t02_memory_layout.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def _shares(a: torch.Tensor, b: torch.Tensor) -> bool:
    """True when both tensors are headers over the same storage."""
    # Comparing the storages' addresses is the public way to ask this question.
    # `a.data_ptr()` would not do: a slice starts at a different address although
    # it lives in the same buffer.
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def contiguity(rows: int = 3, cols: int = 4) -> list[dict[str, Any]]:
    """Which views are contiguous, and what `contiguous()` does about it.

    Contiguous means: walking the tensor in row-major order (last index fastest)
    visits storage slots one after another. Some operations, `view` among them,
    need that, and many kernels are faster when it holds.
    """
    base = torch.arange(rows * cols, dtype=torch.float32).reshape(rows, cols)
    out = []
    for name, t in {
        "base": base,
        # A block of whole rows is still one unbroken run of storage.
        "base[1:]": base[1:],
        "base[:, 1:]": base[:, 1:],
        "base[:, ::2]": base[:, ::2],
        "base.T": base.T,
        "base[:, :1].expand(rows, cols)": base[:, :1].expand(rows, cols),
    }.items():
        fixed = t.contiguous()
        out.append(
            {
                "tensor": name,
                "stride": t.stride(),
                "is_contiguous": t.is_contiguous(),
                # contiguous() is free when nothing has to change: it returns
                # the same object. Otherwise it copies into a fresh buffer.
                "contiguous() returns self": fixed is t,
                "contiguous() copied": not _shares(fixed, t),
                "stride after contiguous()": fixed.stride(),
            }
        )
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(contiguity())
