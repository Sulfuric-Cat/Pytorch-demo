"""One storage, many tensors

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


def storage_and_views(rows: int = 3, cols: int = 4) -> list[dict[str, Any]]:
    """The header of a tensor and of several views of it.

    Every row is a different tensor object, yet all but the last point into the
    same storage: only shape, strides and offset differ.
    """
    base = torch.arange(rows * cols, dtype=torch.float32).reshape(rows, cols)
    candidates = {
        "base": base,
        "base[1:]": base[1:],
        "base[:, 1]": base[:, 1],
        "base[:, ::2]": base[:, ::2],
        "base.T": base.T,
        "base.view(-1)": base.view(-1),
        "base.unsqueeze(0)": base.unsqueeze(0),
        # clone is the one entry that allocates a new buffer.
        "base.clone()": base.clone(),
    }
    out = []
    for name, t in candidates.items():
        out.append(
            {
                "tensor": name,
                "shape": tuple(t.shape),
                "stride": t.stride(),
                "storage_offset": t.storage_offset(),
                # data_ptr is the address of the tensor's first element, so it
                # moves with the offset: storage address + offset * element size.
                "data_ptr - storage ptr (bytes)": t.data_ptr() - t.untyped_storage().data_ptr(),
                "storage bytes": t.untyped_storage().nbytes(),
                "shares base's storage": _shares(t, base),
            }
        )
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(storage_and_views())
