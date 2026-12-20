"""Lazy conjugation: conj() is a view with a flag

From torch-tour core/09, Complex numbers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t09_complex.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def lazy_conjugation() -> dict[str, Any]:
    """`conj()` copies nothing: it returns a view whose conjugate bit is set.

    Kernels read the bit and conjugate on the fly, so `x.conj() @ y` or `x.mH`
    cost no extra pass over memory. The price: the view aliases the original,
    and code that looks at raw memory must resolve the bit first.
    """
    z = torch.tensor([1 + 2j, 3 - 1j])
    c = z.conj()
    resolved = c.resolve_conj()
    physical = torch.conj_physical(z)
    out: dict[str, Any] = {
        "z": z,
        "c = z.conj()": c,
        "c.is_conj()": c.is_conj(),
        "c shares z's memory": c.data_ptr() == z.data_ptr(),
        # resolve_conj materializes the conjugate into new memory.
        "c.resolve_conj().is_conj()": torch.is_conj(resolved),
        "resolve_conj shares memory": torch.resolve_conj(c).data_ptr() == z.data_ptr(),
        # conj_physical always computes a new tensor (what conj did before 1.10).
        "torch.conj_physical(z).is_conj()": physical.is_conj(),
        "z.conj().conj().is_conj()": z.conj().conj().is_conj(),
        # The result of arithmetic is a fresh tensor without the bit.
        "(c * 2).is_conj()": (c * 2).is_conj(),
        # On a real tensor conj() has nothing to do and returns it unchanged.
        "torch.ones(2).conj().is_conj()": torch.ones(2).conj().is_conj(),
    }

    m = torch.tensor([[1 + 1j, 2 - 1j], [0 + 3j, 4 + 0j]])
    out |= {
        # Conjugate transposes are lazy in both the transpose and the conj.
        "m.mH.is_conj()  (matrix conjugate transpose)": m.mH.is_conj(),
        "m.H.is_conj()": m.H.is_conj(),
        "torch.adjoint(m) equals m.mH": bool(torch.equal(torch.adjoint(m), m.mH)),
        "m.mT.is_conj()  (transpose only)": m.mT.is_conj(),
    }

    # Pitfall: an in-place write to the view lands in the original's memory.
    alias_source = torch.tensor([1 + 2j])
    alias_source.conj().add_(1)
    out["z after z.conj().add_(1), z = 1+2j"] = alias_source

    # Pitfall: NumPy and view_as_real see raw memory and know no conjugate bit.
    try:
        c.numpy()
    except RuntimeError as err:
        out["c.numpy()"] = "RuntimeError: " + str(err)
    out["c.resolve_conj().numpy()"] = str(c.resolve_conj().numpy())

    # The same trick exists for negation: the imaginary part of a conjugated
    # view is the original imaginary part with a lazy minus sign.
    neg = c.imag
    out |= {
        "c.imag": neg,
        "c.imag.is_neg()": torch.is_neg(neg),
        "c.imag.resolve_neg().is_neg()": neg.resolve_neg().is_neg(),
        "torch.resolve_neg(c.imag)": torch.resolve_neg(neg),
    }
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(lazy_conjugation())
