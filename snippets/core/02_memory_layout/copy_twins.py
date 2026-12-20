"""The copying twins: view_copy, permute_copy and friends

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


def copy_twins() -> list[dict[str, Any]]:
    """Each view op has a `*_copy` function that returns the same values in fresh memory.

    They exist for compilers and functional transforms, which want graphs free
    of aliasing, and are handy when you want "this view, but safe to mutate"
    in one call instead of `op(x).clone()`.
    """
    x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    z = torch.complex(torch.ones(2), torch.zeros(2))
    # Each entry pairs the copying function with the view op it mirrors.
    # alias_copy mirrors the identity view (a plain second reference to x).
    pairs = {
        "alias_copy": (torch.alias_copy(x), x),
        "as_strided_copy": (torch.as_strided_copy(x, (2, 2), (1, 2)), x.as_strided((2, 2), (1, 2))),
        "detach_copy": (torch.detach_copy(x), x.detach()),
        "diagonal_copy": (torch.diagonal_copy(x, dim1=1, dim2=2), x.diagonal(dim1=1, dim2=2)),
        "expand_copy": (torch.expand_copy(x[:, :1], (2, 3, 4)), x[:, :1].expand(2, 3, 4)),
        "narrow_copy": (torch.narrow_copy(x, 2, 1, 2), x.narrow(2, 1, 2)),
        "permute_copy": (torch.permute_copy(x, (2, 0, 1)), x.permute(2, 0, 1)),
        "select_copy": (torch.select_copy(x, 1, 0), x.select(1, 0)),
        "slice_copy": (torch.slice_copy(x, 2, 1, 4, 2), x[:, :, 1:4:2]),
        "squeeze_copy": (torch.squeeze_copy(x[:1]), x[:1].squeeze()),
        "t_copy": (torch.t_copy(x[0]), x[0].t()),
        "transpose_copy": (torch.transpose_copy(x, 0, 1), x.transpose(0, 1)),
        "unfold_copy": (torch.unfold_copy(x, 2, 2, 1), x.unfold(2, 2, 1)),
        "unsqueeze_copy": (torch.unsqueeze_copy(x, 1), x.unsqueeze(1)),
        "view_copy": (torch.view_copy(x, (6, 4)), x.view(6, 4)),
        "split_copy": (torch.split_copy(x, 2, dim=2)[1], x.split(2, dim=2)[1]),
        "split_with_sizes_copy": (
            torch.split_with_sizes_copy(x, [1, 3], dim=2)[1],
            x.split([1, 3], dim=2)[1],
        ),
        "unbind_copy": (torch.unbind_copy(x, 0)[1], x.unbind(0)[1]),
        "view_as_real_copy": (torch.view_as_real_copy(z), torch.view_as_real(z)),
    }
    rows = []
    for name, (copied, viewed) in pairs.items():
        source = z if name == "view_as_real_copy" else x
        rows.append(
            {
                "function": name,
                "same values as the view": torch.equal(copied, viewed),
                "view shares storage": _shares(viewed, source),
                "copy shares storage": _shares(copied, source),
            }
        )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(copy_twins())
