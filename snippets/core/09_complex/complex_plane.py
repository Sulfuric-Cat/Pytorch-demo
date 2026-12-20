"""The complex plane: multiplication rotates and scales

From torch-tour core/09, Complex numbers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t09_complex.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def complex_plane(modulus: float = 0.8, angle_degrees: float = 60.0) -> dict[str, Any]:
    """Multiply a set of points by one complex number w, and conjugate them.

    Multiplying by w = r * exp(i * theta) multiplies every modulus by r and adds
    theta to every angle. Conjugation mirrors the plane in the real axis.
    """
    # An "L" shape, so that rotation and mirroring are easy to tell apart.
    points = torch.complex(
        torch.tensor([1.0, 1.0, 1.0, 1.0, 1.25, 1.5]),
        torch.tensor([0.75, 0.5, 0.25, 0.0, 0.0, 0.0]),
    )
    w = torch.polar(torch.tensor(modulus), torch.deg2rad(torch.tensor(angle_degrees)))
    product = points * w
    return {
        "w": w,
        "points": {"z": points, "z * w": product, "conj(z)": torch.conj(points).resolve_conj()},
        "facts": {
            "w": w,
            "|z * w| / |z|": (product.abs() / points.abs())[0],
            "angle(z * w) - angle(z) in degrees": torch.rad2deg(torch.angle(product / points)[0]),
            "angle(conj(z)) == -angle(z)": bool(
                torch.allclose(points.conj().angle(), -points.angle())
            ),
            # Euler's formula: exp(i * pi) = -1, up to float32 rounding.
            "exp(1j * pi)": torch.exp(1j * torch.tensor(torch.pi)),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(complex_plane())
