"""Complex dtypes and how to build them

From torch-tour core/09, Complex numbers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t09_complex.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def complex_basics(re: float = 3.0, im: float = 4.0) -> dict[str, Any]:
    """Create the number re + im*j in several ways and take it apart again."""
    z = torch.tensor(complex(re, im))
    # torch.complex pairs two real tensors of the same dtype; polar takes
    # modulus and angle. Both give float32 -> complex64, float64 -> complex128.
    from_parts = torch.complex(torch.tensor(re), torch.tensor(im))
    from_polar = torch.polar(torch.abs(z), torch.angle(z))
    double = torch.complex(torch.tensor(re, dtype=torch.float64), torch.tensor(0.0).double())

    writable = torch.tensor([complex(re, im), 1j])
    # .real and .imag are views into the complex tensor's memory, not copies.
    writable.imag[0] = 0.0

    g = torch.Generator().manual_seed(0)
    noise = torch.randn(20000, dtype=torch.complex64, generator=g)
    return {
        "torch.tensor(complex(re, im))": z,
        "dtype (follows the float32 default)": _name(z.dtype),
        "bytes per element": z.element_size(),
        "torch.complex(re, im)": from_parts,
        "torch.polar(abs, angle)": from_polar,
        "from float64 parts": _name(double.dtype),
        "complex64.to_real(), float64.to_complex()": (
            _name(torch.complex64.to_real()),
            _name(torch.float64.to_complex()),
        ),
        "torch.is_complex(z)": torch.is_complex(z),
        "z.real, z.imag": (torch.real(z), torch.imag(z)),
        # abs and angle return real tensors.
        "abs(z)  (modulus)": torch.abs(z),
        "angle(z)  (radians)": torch.angle(z),
        # sgn is z / |z|: the point on the unit circle in z's direction.
        "sgn(z)": torch.sgn(z),
        "z.item()": z.item(),
        "after writable.imag[0] = 0": writable,
        # A Python complex scalar promotes a real tensor to complex.
        "(torch.ones(2) * 1j).dtype": _name((torch.ones(2) * 1j).dtype),
        # Real functions do not switch to complex results on their own.
        "sqrt(tensor(-1.0))": torch.sqrt(torch.tensor(-1.0)),
        "sqrt(tensor(-1.0 + 0j))": torch.sqrt(torch.tensor(-1.0 + 0j)),
        # Complex standard normal: total variance 1, half in each part.
        "randn(complex64): var of real part": round(noise.real.var().item(), 3),
        "randn(complex64): mean of |z|^2": round(noise.abs().pow(2).mean().item(), 3),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(complex_basics())
