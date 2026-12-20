"""Operations that do not support complex tensors

From torch-tour core/09, Complex numbers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t09_complex.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from typing import Any

import torch
from torch import nn


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def unsupported_ops() -> list[dict[str, Any]]:
    """Try a range of operations on a complex64 tensor and report which run.

    Complex numbers have no ordering, so everything built on comparison (max,
    sort, clamp, ReLU) has no definition; other gaps are simply not implemented.
    """
    g = torch.Generator().manual_seed(0)
    z = torch.randn(4, dtype=torch.complex64, generator=g)
    f = nn.functional
    # (operation, callable, what to use instead when it fails)
    cases = [
        # --- need an ordering ---
        ("z < z", lambda: z < z, "compare z.abs() or the parts"),
        ("z.max()", lambda: z.max(), "z[z.abs().argmax()]"),
        ("z.sort()", lambda: z.sort(), "z[z.abs().argsort()]"),
        ("z.clamp(0, 1)", lambda: z.clamp(0, 1), "clamp view_as_real(z) or z.abs()"),
        ("torch.relu(z)", lambda: torch.relu(z), "relu on view_as_real(z)"),
        ("z.floor()", lambda: z.floor(), "floor on view_as_real(z)"),
        ("torch.sign(z)", lambda: torch.sign(z), "torch.sgn(z)"),
        ("z.median()", lambda: z.median(), ""),
        # --- not implemented for complex ---
        ("torch.softmax(z, 0)", lambda: torch.softmax(z, 0), ""),
        ("torch.erf(z)", lambda: torch.erf(z), ""),
        ("f.gelu(z)", lambda: f.gelu(z), ""),
        ("f.mse_loss(z, z)", lambda: f.mse_loss(z, z), "(a - b).abs().pow(2).mean()"),
        ("nn.LayerNorm(4, dtype=complex64)(z)", lambda: nn.LayerNorm(4, dtype=z.dtype)(z), ""),
        # --- supported ---
        ("z == z", lambda: z == z, ""),
        ("z.sum(), z.mean(), z.prod()", lambda: z.sum() + z.mean() + z.prod(), ""),
        ("z.abs()", lambda: z.abs(), ""),
        ("z.exp(), z.log(), z.sqrt()", lambda: z.exp() + z.log() + z.sqrt(), ""),
        ("torch.tanh(z), torch.sigmoid(z)", lambda: torch.tanh(z) + torch.sigmoid(z), ""),
        ("z.std()", lambda: z.std(), ""),
        ("f.l1_loss(z, z)", lambda: f.l1_loss(z, z), ""),
        ("nn.Linear(4, 2, dtype=complex64)(z)", lambda: nn.Linear(4, 2, dtype=z.dtype)(z), ""),
        ("f.dropout(z, 0.5)", lambda: f.dropout(z, 0.5), ""),
        ("torch.randn_like(z)", lambda: torch.randn_like(z), ""),
    ]
    rows = []
    for name, run, instead in cases:
        row = {"operation": name, "works": True, "result dtype": "", "error": "", "instead": ""}
        try:
            row["result dtype"] = _name(run().dtype)
        except (RuntimeError, TypeError, NotImplementedError) as err:
            row |= {"works": False, "error": type(err).__name__, "instead": instead}
        rows.append(row)
    # Casting to a real dtype is allowed but drops the imaginary part. PyTorch
    # warns about it only the first time in a process, so a later cast that
    # loses data is silent; the demo mutes the warning rather than rely on it.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        real = z.to(torch.float32)
    rows.append(
        {
            "operation": "z.to(torch.float32)",
            "works": bool(torch.equal(real, z.real)),
            "result dtype": _name(real.dtype),
            "error": "UserWarning (once per process): discards the imaginary part",
            "instead": "z.real, z.abs() or view_as_real(z), whichever is meant",
        }
    )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(unsupported_ops())
