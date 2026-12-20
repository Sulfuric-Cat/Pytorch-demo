"""DLPack: zero-copy exchange between libraries

From torch-tour core/13, Serialization and interop. Runs on its own; needs numpy, torch.

Generated from src/torch_tour/core/t13_serialization.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils import dlpack


def _error(err: Exception, limit: int = 110) -> str:
    """The first line of an error message, prefixed with its type."""
    first = str(err).strip().splitlines()[0] if str(err).strip() else ""
    return f"{type(err).__name__}: {first[:limit]}"


def dlpack_exchange() -> dict[str, Any]:
    """Hand a tensor to NumPy and back through the DLPack protocol.

    DLPack is a small C struct (pointer, shape, strides, dtype, device) that
    array libraries agree on. The consumer calls the producer's `__dlpack__`,
    and both end up viewing the same memory: no copy, and writes on either
    side are visible to the other.
    """
    array = np.arange(6, dtype=np.float32).reshape(2, 3)
    tensor = torch.from_dlpack(array)
    tensor[0, 0] = 100.0
    back = np.from_dlpack(tensor)
    back[1, 2] = -1.0
    out: dict[str, Any] = {
        "numpy array after tensor[0, 0] = 100": array.tolist(),
        "tensor after back[1, 2] = -1": tensor.tolist(),
        "torch.utils.dlpack.from_dlpack is the same function": dlpack.from_dlpack(array).data_ptr()
        == tensor.data_ptr(),
        "tensor.__dlpack_device__()": str(tensor.__dlpack_device__()),
        "type(tensor.__dlpack__())": type(tensor.__dlpack__()).__name__,
        "from_dlpack(array, copy=True) shares memory": torch.from_dlpack(
            array, copy=True
        ).data_ptr()
        == tensor.data_ptr(),
    }
    # Strides travel along: a transposed tensor stays a strided view.
    transposed = np.from_dlpack(torch.arange(12.0).reshape(3, 4).T)
    out["np view of a transposed tensor: strides (bytes)"] = transposed.strides

    # The legacy route through an explicit capsule; a capsule is single-use.
    capsule = dlpack.to_dlpack(tensor)
    out["to_dlpack capsule, first use shares"] = (
        torch.from_dlpack(capsule).data_ptr() == tensor.data_ptr()
    )
    try:
        torch.from_dlpack(capsule)
    except RuntimeError as err:
        out["the same capsule a second time"] = _error(err, 60)

    for name, value in {
        "export a tensor that requires grad": torch.ones(2, requires_grad=True),
        "export a tensor with the conjugate bit": torch.tensor([1 + 2j]).conj(),
        "bfloat16 to NumPy (NumPy has no bfloat16)": torch.ones(2, dtype=torch.bfloat16),
    }.items():
        try:
            np.from_dlpack(value)
            out[name] = "ok"
        except BufferError as err:
            out[name] = _error(err)

    # New in 2.15: an export-only wrapper that marks the data read-only for
    # the consumer. NumPy honours the flag; torch's own import ignores it.
    source = torch.arange(4.0)
    wrapped = dlpack.ReadOnlyTensorWrapper(source)
    view = np.from_dlpack(wrapped)
    out["ReadOnlyTensorWrapper -> NumPy writeable"] = bool(view.flags.writeable)
    try:
        wrapped + 1
    except RuntimeError as err:
        out["wrapped + 1"] = _error(err, 60)
    reimported = torch.from_dlpack(wrapped)
    reimported[0] = 9.0
    out["torch.from_dlpack(wrapper) then [0] = 9: source"] = source.tolist()

    # The reverse pitfall: a read-only NumPy array becomes a writable tensor.
    frozen = np.arange(3.0)
    frozen.flags.writeable = False
    torch.from_dlpack(frozen)[0] = 7.0
    out["read-only NumPy array after a write through torch"] = frozen.tolist()
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(dlpack_exchange())
