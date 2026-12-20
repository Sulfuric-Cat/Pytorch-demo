"""Type promotion: what dtype comes out when two go in

From torch-tour core/01, Tensor creation, dtypes and devices. Runs on its own; needs torch.

Generated from src/torch_tour/core/t01_tensor_creation.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch

# The dtypes worth knowing by name. Quantized dtypes (quint8, qint8) are left
# out on purpose: they are deprecated in favor of torchao (see docs/coverage.md).
DTYPES: tuple[torch.dtype, ...] = (
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.complex64,
    torch.complex128,
)


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def promotion_matrix() -> dict[str, Any]:
    """torch.promote_types for every pair of dtypes, plus the rules for Python scalars."""
    names = [_name(d) for d in DTYPES]
    matrix = [[_name(torch.promote_types(a, b)) for b in DTYPES] for a in DTYPES]

    i32 = torch.ones(2, dtype=torch.int32)
    f16 = torch.ones(2, dtype=torch.float16)
    scalars = {
        # A Python scalar never widens a tensor of the same kind: this is why
        # `x * 2.0` keeps a float16 tensor at float16.
        "int32 tensor + 1 (python int)": _name(torch.result_type(i32, 1)),
        "float16 tensor * 2.0 (python float)": _name(torch.result_type(f16, 2.0)),
        # A scalar of a higher kind (float over int) does change the kind, and
        # the result takes the default float dtype.
        "int32 tensor + 1.5 (python float)": _name(torch.result_type(i32, 1.5)),
        "int32 tensor + 1j (python complex)": _name(torch.result_type(i32, 1j)),
        # Two tensors promote by dtype alone.
        "int32 tensor + float16 tensor": _name(torch.result_type(i32, f16)),
    }
    f32, f64, c64 = torch.float32, torch.float64, torch.complex64
    casts = {
        # Not allowed: the fraction would be lost.
        "can_cast(float32 -> int32)": torch.can_cast(f32, torch.int32),
        "can_cast(int32 -> float32)": torch.can_cast(torch.int32, f32),
        # Allowed although lossy: casting within one kind is always permitted.
        "can_cast(float64 -> float32)": torch.can_cast(f64, f32),
        "can_cast(complex64 -> float32)": torch.can_cast(c64, f32),
    }
    return {"names": names, "matrix": matrix, "scalars": scalars, "casts": casts}


if __name__ == "__main__":
    from pprint import pprint

    pprint(promotion_matrix())
