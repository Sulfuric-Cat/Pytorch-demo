"""Bitwise and logical operations

From torch-tour core/04, Elementwise math, broadcasting and reductions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t04_math_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def bitwise_and_logical(a: int = 12, b: int = 10, shift: int = 2) -> list[dict[str, Any]]:
    """Bitwise ops act on each bit of an integer; logical ops treat any nonzero value as True."""
    x, y = torch.tensor(a, dtype=torch.int8), torch.tensor(b, dtype=torch.int8)

    def bits(value: int) -> str:
        # Two's complement in 8 bits, so that negative results are readable too.
        return format(value & 0xFF, "08b")

    results = {
        "a": x,
        "b": y,
        "bitwise_and(a, b)   a & b": torch.bitwise_and(x, y),
        "bitwise_or(a, b)    a | b": torch.bitwise_or(x, y),
        "bitwise_xor(a, b)   a ^ b": torch.bitwise_xor(x, y),
        # NOT flips every bit, which in two's complement is -a - 1.
        "bitwise_not(a)      ~a": torch.bitwise_not(x),
        # Shifting left by k multiplies by 2**k; shifting right divides, keeping
        # the sign (an arithmetic shift).
        f"bitwise_left_shift(a, {shift})   a << {shift}": torch.bitwise_left_shift(x, shift),
        f"bitwise_right_shift(a, {shift})  a >> {shift}": torch.bitwise_right_shift(x, shift),
        f"bitwise_right_shift(-a, {shift})": torch.bitwise_right_shift(-x, shift),
    }
    rows = [
        {"operation": name, "value": int(value), "bits (int8)": bits(int(value))}
        for name, value in results.items()
    ]
    # Logical ops return bool and accept any dtype: nonzero counts as True.
    for name, value in {
        "logical_and(a, b)": torch.logical_and(x, y),
        "logical_or(a, 0)": torch.logical_or(x, torch.tensor(0)),
        "logical_xor(a, b)": torch.logical_xor(x, y),
        "logical_not(a)": torch.logical_not(x),
    }.items():
        rows.append({"operation": name, "value": bool(value), "bits (int8)": ""})
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(bitwise_and_logical())
