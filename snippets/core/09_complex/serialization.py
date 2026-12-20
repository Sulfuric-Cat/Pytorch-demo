"""Saving and loading complex tensors

From torch-tour core/09, Complex numbers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t09_complex.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import io
from typing import Any

import torch


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def serialization() -> dict[str, Any]:
    """Round trips through `torch.save` / `torch.load`, including the lazy bits."""

    def round_trip(obj: Any) -> tuple[Any, int]:
        buffer = io.BytesIO()
        torch.save(obj, buffer)
        size = buffer.getbuffer().nbytes
        buffer.seek(0)
        return torch.load(buffer), size

    z = torch.tensor([1 + 2j, 3 - 1j])
    # complex tensors pass the default weights_only=True load.
    loaded, _ = round_trip({"z": z, "conj": z.conj()})
    neg, _ = round_trip(z.conj().imag)
    small, _ = round_trip(torch.zeros(1000, dtype=torch.complex64))
    _, bytes64 = round_trip(torch.zeros(1000, dtype=torch.complex64))
    _, bytes128 = round_trip(torch.zeros(1000, dtype=torch.complex128))

    out = {
        "loaded z": loaded["z"],
        "dtype survives": _name(loaded["z"].dtype),
        # The conjugate bit is saved as a flag, not resolved...
        "loaded conj.is_conj()": loaded["conj"].is_conj(),
        "loaded conj": loaded["conj"],
        # ...and the two tensors still share one storage after loading.
        "z and conj share memory after load": loaded["conj"].data_ptr() == loaded["z"].data_ptr(),
        "loaded z.conj().imag: is_neg(), values": (neg.is_neg(), neg),
        "file bytes for 1000 complex64 / complex128": (bytes64, bytes128),
        "loaded zeros dtype": _name(small.dtype),
    }
    try:
        # z.real is a float32 view of complex64 memory. The file format stores
        # each storage once with one element type, so this pair cannot be saved.
        round_trip({"z": z, "real": z.real})
    except RuntimeError as err:
        out["save({'z': z, 'real': z.real})"] = "RuntimeError: " + str(err)
    cloned, _ = round_trip({"z": z, "real": z.real.clone()})
    out["save({'z': z, 'real': z.real.clone()})"] = cloned["real"]
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(serialization())
