"""view_as_real and view_as_complex

From torch-tour core/09, Complex numbers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t09_complex.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def real_views(rows: int = 2, cols: int = 3) -> dict[str, Any]:
    """See a complex tensor as real pairs, and the reverse, without copying.

    This is the bridge to code that only handles real tensors: view the data
    as (..., 2) floats, do the real work, view it back.
    """
    g = torch.Generator().manual_seed(0)
    z = torch.randn(rows, cols, dtype=torch.complex64, generator=g)
    pairs = torch.view_as_real(z)
    before = z[0, 0].clone()
    # Writing a real number changes the complex tensor: same memory.
    pairs[0, 0, 1] = 0.0

    back = torch.view_as_complex(pairs)

    # A real-only operation applied to both parts at once, e.g. the
    # "split ReLU" used by complex-valued networks. torch.relu(z) would raise.
    split_relu = torch.view_as_complex(torch.relu(torch.view_as_real(z)))

    out = {
        "z.shape, z.dtype": (tuple(z.shape), _name(z.dtype)),
        "view_as_real(z).shape, dtype": (tuple(pairs.shape), _name(pairs.dtype)),
        "z[0, 0] before": before,
        "z[0, 0] after pairs[0, 0, 1] = 0": z[0, 0].clone(),
        "view_as_real shares memory": pairs.data_ptr() == z.data_ptr(),
        "view_as_complex(pairs) shares memory": back.data_ptr() == z.data_ptr(),
        "z": z,
        "relu on both parts through the real view": split_relu,
    }
    try:
        # The last dimension must hold exactly (real, imaginary).
        torch.view_as_complex(torch.zeros(3, 3))
    except RuntimeError as err:
        out["view_as_complex(zeros(3, 3))"] = "RuntimeError: " + str(err)
    try:
        # A conjugated view has no memory that matches its values.
        torch.view_as_real(z.conj())
    except RuntimeError as err:
        out["view_as_real(z.conj())"] = "RuntimeError: " + str(err).split(".")[0]
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(real_views())
