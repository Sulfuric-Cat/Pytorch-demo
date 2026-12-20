"""Matrix functions: exp, power, square root

From torch-tour core/05, Linear algebra. Runs on its own; needs torch.

Generated from src/torch_tour/core/t05_linalg.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch

LA = torch.linalg


def matrix_functions(degrees: float = 90.0, power: int = 3, frames: int = 6) -> dict[str, Any]:
    """Functions of a whole matrix, which are not the elementwise functions.

    `matrix_exp` sums the power series I + A + A²/2! + ... It turns a generator
    of motion into the motion: the exponential of a skew-symmetric matrix is a rotation.
    """
    theta = math.radians(degrees)
    generator = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.float64)
    rotation = LA.matrix_exp(theta * generator)
    expected = torch.tensor(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]],
        dtype=torch.float64,
    )
    # An arrow-like outline, rotated in equal steps up to theta: one matrix_exp
    # call on a batch of matrices.
    shape = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 0.3], [0.3, 0.3], [0.3, 1.0], [0.0, 1.0], [0.0, 0.0]],
        dtype=torch.float64,
    )
    fractions = torch.linspace(0, 1, frames, dtype=torch.float64)
    rotations = LA.matrix_exp(fractions.reshape(-1, 1, 1) * theta * generator)
    outlines = shape @ rotations.mT  # (frames, points, 2)

    a = torch.tensor([[2.0, 1.0], [1.0, 3.0]], dtype=torch.float64)  # symmetric positive-definite
    b = torch.tensor([[0.0, 1.0], [0.0, 0.0]], dtype=torch.float64)
    root = LA.matrix_sqrth(a)
    return {
        "matrix_exp(theta * G)": rotation,
        "is the rotation by theta": bool(torch.allclose(rotation, expected, atol=1e-12)),
        "torch.exp(theta * G)  (elementwise, not the same)": torch.exp(theta * generator),
        "outlines": {
            f"{float(f) * degrees:.0f}°": (outlines[i, :, 0], outlines[i, :, 1])
            for i, f in enumerate(fractions)
        },
        # exp(A + B) = exp(A) exp(B) only holds when A and B commute.
        "exp(A + B) == exp(A) exp(B) for non-commuting A, B": bool(
            torch.allclose(LA.matrix_exp(a + b), LA.matrix_exp(a) @ LA.matrix_exp(b))
        ),
        "exp(A + A) == exp(A) exp(A)": bool(
            torch.allclose(LA.matrix_exp(a + a), LA.matrix_exp(a) @ LA.matrix_exp(a))
        ),
        # matrix_power uses repeated squaring; negative powers invert first.
        f"matrix_power(A, {power})": LA.matrix_power(a, power),
        "equals A @ A @ ... @ A": bool(
            torch.allclose(LA.matrix_power(a, power), LA.multi_dot([a] * power) if power > 1 else a)
        ),
        "matrix_power(A, 0)": LA.matrix_power(a, 0),
        # matrix_sqrth: the symmetric positive-definite X with X X = A.
        "matrix_sqrth(A)": root,
        "X @ X == A": bool(torch.allclose(root @ root, a, atol=1e-12)),
        # The elementwise square root is a different thing altogether.
        "torch.sqrt(A) @ torch.sqrt(A) == A": bool(torch.allclose(a.sqrt() @ a.sqrt(), a)),
        "torch.matrix_exp / torch.matrix_power are the same functions": bool(
            torch.equal(torch.matrix_exp(a), LA.matrix_exp(a))
            and torch.equal(torch.matrix_power(a, 2), LA.matrix_power(a, 2))
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(matrix_functions())
