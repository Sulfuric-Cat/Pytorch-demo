"""Print options

From torch-tour core/01, Tensor creation, dtypes and devices. Runs on its own; needs torch.

Generated from src/torch_tour/core/t01_tensor_creation.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import torch


def print_options(
    precision: int = 2, sci_mode: bool = False, edgeitems: int = 2, linewidth: int = 80
) -> dict[str, str]:
    """How set_printoptions changes what `print(tensor)` shows (not what is stored)."""
    t = torch.tensor([[1.0, 1 / 3, 1234.5678], [1e-4, torch.pi, -2.5]])
    # Tensors with more than 1000 elements (the default `threshold`) are printed
    # summarised, showing `edgeitems` values at each end.
    long = torch.arange(2000.0)
    before = {"default: small tensor": str(t), "default: 2000 elements": str(long)}
    try:
        torch.set_printoptions(
            precision=precision, sci_mode=sci_mode, edgeitems=edgeitems, linewidth=linewidth
        )
        after = {"custom: small tensor": str(t), "custom: 2000 elements": str(long)}
    finally:
        torch.set_printoptions(profile="default")  # process-wide setting: always restore it
    return before | after


if __name__ == "__main__":
    from pprint import pprint

    pprint(print_options())
