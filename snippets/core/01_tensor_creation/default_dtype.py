"""The default dtype

From torch-tour core/01, Tensor creation, dtypes and devices. Runs on its own; needs numpy, torch.

Generated from src/torch_tour/core/t01_tensor_creation.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import numpy as np
import torch


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def default_dtype() -> dict[str, str]:
    """What dtype Python numbers become, and how set_default_dtype changes it."""
    saved = torch.get_default_dtype()
    try:
        out = {
            "default": _name(saved),
            # A Python float takes the default float dtype.
            "tensor(1.5)": _name(torch.tensor(1.5).dtype),
            # A Python int is always int64, whatever the default is.
            "tensor(1)": _name(torch.tensor(1).dtype),
            "tensor(True)": _name(torch.tensor(True).dtype),
            # Complex follows the float default: float32 -> complex64.
            "tensor(1 + 2j)": _name(torch.tensor(1 + 2j).dtype),
            "arange(3)": _name(torch.arange(3).dtype),
            "arange(3.0)": _name(torch.arange(3.0).dtype),
            # NumPy arrays keep their own dtype.
            "tensor(np.float64 array)": _name(torch.tensor(np.zeros(2)).dtype),
        }
        torch.set_default_dtype(torch.float64)
        out["after set_default_dtype(float64): tensor(1.5)"] = _name(torch.tensor(1.5).dtype)
        out["after set_default_dtype(float64): tensor(1 + 2j)"] = _name(torch.tensor(1 + 2j).dtype)
    finally:
        # The default is process-wide state. Restoring it keeps this demo from
        # changing every other notebook cell that runs afterwards.
        torch.set_default_dtype(saved)
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(default_dtype())
