"""Asking a tensor what it is: predicates

From torch-tour core/01, Tensor creation, dtypes and devices. Runs on its own; needs torch.

Generated from src/torch_tour/core/t01_tensor_creation.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def predicates() -> list[dict[str, Any]]:
    """The is_* functions, plus typename, on a few kinds of input."""
    with torch.inference_mode():
        inference = torch.ones(2)
    samples = {
        "float32 tensor": torch.ones(2),
        "uint8 tensor": torch.ones(2, dtype=torch.uint8),
        "complex64 tensor": torch.ones(2, dtype=torch.complex64),
        # Created under inference_mode: cheaper, but it can never join autograd.
        "inference tensor": inference,
    }
    rows = []
    for name, t in samples.items():
        rows.append(
            {
                "input": name,
                "is_floating_point": torch.is_floating_point(t),
                "is_complex": torch.is_complex(t),
                # Unsigned integer and bool dtypes are not signed.
                "is_signed": torch.is_signed(t),
                "is_inference": torch.is_inference(t),
                "is_same_size as ones(2)": torch.is_same_size(t, torch.ones(2)),
                # The legacy type name encodes dtype (and device for CUDA tensors).
                "typename": torch.typename(t),
            }
        )
    # is_nonzero only accepts one element; for more it raises, like bool(tensor).
    try:
        torch.is_nonzero(torch.ones(2))
        many = "no error"
    except RuntimeError as err:
        many = str(err)
    rows.append(
        {
            "input": "is_nonzero / is_storage",
            "is_floating_point": None,
            "is_complex": None,
            "is_signed": None,
            "is_inference": None,
            "is_same_size as ones(2)": None,
            "typename": f"is_nonzero(tensor([1.])) = {torch.is_nonzero(torch.tensor([1.0]))}; "
            f"with two elements: {many}; "
            f"is_storage(t.untyped_storage()) = {torch.is_storage(torch.ones(1).untyped_storage())}",
        }
    )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(predicates())
