"""Complex arithmetic and linear algebra

From torch-tour core/09, Complex numbers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t09_complex.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def arithmetic_and_linalg(angle_degrees: float = 90.0) -> dict[str, Any]:
    """Where complex numbers appear in linear algebra, even from real input.

    `angle_degrees` sets a real rotation matrix: it has no real eigenvectors
    (no direction is left unchanged), so its eigenvalues are complex.
    """
    a = torch.tensor([1 + 2j, 3 - 1j])
    b = torch.tensor([2 - 1j, 1j])
    theta = torch.deg2rad(torch.tensor(angle_degrees))
    rotation = torch.stack(
        [torch.stack([theta.cos(), -theta.sin()]), torch.stack([theta.sin(), theta.cos()])]
    )
    # eig always returns complex tensors, because real matrices can need them.
    eigenvalues = torch.linalg.eig(rotation).eigenvalues

    # A Hermitian matrix (equal to its conjugate transpose) has real
    # eigenvalues; eigh exploits that and returns a real tensor.
    hermitian = torch.tensor([[2, 1 - 1j], [1 + 1j, 3]])
    spectrum = torch.fft.fft(torch.tensor([0.0, 1.0, 0.0, -1.0]))
    return {
        "a * b": a * b,
        "a / b": a / b,
        "a ** 2": a**2,
        "a.exp()": a.exp(),
        # dot multiplies as is; vdot conjugates its first argument, which is
        # the inner product whose value for (a, a) is the squared length.
        "torch.dot(a, a)": torch.dot(a, a),
        "torch.vdot(a, a)": torch.vdot(a, a),
        "torch.linalg.vector_norm(a) ** 2": torch.linalg.vector_norm(a) ** 2,
        "rotation matrix": rotation,
        "eig(rotation).eigenvalues": eigenvalues,
        "their angles in degrees": torch.rad2deg(eigenvalues.angle()),
        "hermitian == hermitian.mH": bool(torch.equal(hermitian, hermitian.mH)),
        "eigh(hermitian).eigenvalues": torch.linalg.eigh(hermitian).eigenvalues,
        "svdvals(hermitian)  (always real)": torch.linalg.svdvals(hermitian),
        "det(hermitian)": torch.linalg.det(hermitian),
        # The spectrum of a real signal is complex: here one sine period.
        "fft([0, 1, 0, -1])": spectrum,
        "fft output dtype": _name(spectrum.dtype),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(arithmetic_and_linalg())
