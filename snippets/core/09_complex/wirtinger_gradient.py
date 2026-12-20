"""Complex autograd: what .grad holds

From torch-tour core/09, Complex numbers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t09_complex.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def wirtinger_gradient(re: float = 0.7, im: float = -0.3) -> dict[str, Any]:
    """The gradient of a real loss with respect to a complex tensor z = x + iy.

    PyTorch stores dL/dx + i * dL/dy in `z.grad`, which is twice the conjugate
    Wirtinger derivative dL/d(conj z). That choice makes `z -= lr * z.grad`
    plain gradient descent on the two real numbers x and y, so real optimizers
    work unchanged. The demo checks it against finite differences.
    """

    def loss(z: torch.Tensor) -> torch.Tensor:
        # Real-valued but not holomorphic in z: it uses both z and conj(z).
        return ((z**2) * (1 + 1j)).real + (z.conj() * z * z).imag

    z = torch.tensor(complex(re, im), dtype=torch.complex128, requires_grad=True)
    loss(z).backward()

    # Finite differences along the real and the imaginary axis.
    eps = 1e-6
    with torch.no_grad():
        d_dx = (loss(z + eps) - loss(z - eps)) / (2 * eps)
        d_dy = (loss(z + 1j * eps) - loss(z - 1j * eps)) / (2 * eps)
    numeric = torch.complex(d_dx, d_dy)

    # The textbook case |z|^2 = x^2 + y^2: dL/dx = 2x, dL/dy = 2y, so grad = 2z.
    w = torch.tensor(complex(re, im), requires_grad=True)
    (w.abs() ** 2).backward()

    # A complex output has no single "the gradient": backward() refuses, and
    # autograd.grad needs the vector for the vector-Jacobian product. For a
    # holomorphic f with grad_outputs=1 the result is conj(f'(z)).
    h = torch.tensor(complex(re, im), requires_grad=True)
    square = h**2
    try:
        square.backward()
        implicit = "ran"
    except RuntimeError as err:
        implicit = "RuntimeError: " + str(err)
    (vjp,) = torch.autograd.grad(square, h, grad_outputs=torch.tensor(1 + 0j))

    probe = torch.randn(3, dtype=torch.complex128, requires_grad=True)
    return {
        "z": z.detach(),
        "z.grad from autograd": z.grad,
        "dL/dx + i dL/dy by finite differences": numeric,
        "they agree": bool(torch.allclose(z.grad, numeric, atol=1e-6)),
        "grad of |z|^2": w.grad,
        "equals 2 * z": bool(torch.allclose(w.grad, 2 * w.detach())),
        "(z**2).backward() for complex output": implicit,
        "grad(z**2, z, grad_outputs=1+0j)": vjp,
        "conj(2 * z)": (2 * h.detach()).conj().resolve_conj(),
        # gradcheck knows the convention and compares both real directions.
        "gradcheck on a complex128 input": torch.autograd.gradcheck(
            lambda t: (t * t.conj()).real.sum(), probe
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(wirtinger_gradient())
