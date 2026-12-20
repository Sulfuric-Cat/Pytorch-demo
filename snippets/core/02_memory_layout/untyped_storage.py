"""UntypedStorage: the raw bytes

From torch-tour core/02, Storage, views, strides and memory layout. Runs on its own; needs torch.

Generated from src/torch_tour/core/t02_memory_layout.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def _shares(a: torch.Tensor, b: torch.Tensor) -> bool:
    """True when both tensors are headers over the same storage."""
    # Comparing the storages' addresses is the public way to ask this question.
    # `a.data_ptr()` would not do: a slice starts at a different address although
    # it lives in the same buffer.
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def untyped_storage(count: int = 4) -> dict[str, Any]:
    """Look at a tensor's storage directly, and build tensors over an existing one.

    A storage is a resizable array of bytes with a device and nothing else: it
    has no dtype and no shape. The typed storages (`FloatStorage` and similar)
    are legacy; `untyped_storage()` is the supported accessor.
    """
    t = torch.arange(1, count + 1, dtype=torch.float32)
    storage = t.untyped_storage()
    as_bytes = storage.tolist()

    # set_ points an existing tensor header at a storage: here the same bytes
    # are read as int32, which shows the IEEE-754 bit patterns of the floats.
    bits = torch.empty(0, dtype=torch.int32).set_(storage)
    # With an offset, size and stride, set_ builds any strided view by hand.
    # The offset counts elements of the tensor's dtype, not bytes.
    every_other = torch.empty(0, dtype=torch.float32).set_(storage, 1, (count // 2,), (2,))

    fresh = torch.UntypedStorage(8)  # eight uninitialised bytes
    copy = storage.clone()
    return {
        "type": type(storage).__name__,
        "isinstance(storage, torch.UntypedStorage)": isinstance(storage, torch.UntypedStorage),
        "storage.nbytes()": storage.nbytes(),
        "len(storage) (bytes, not elements)": len(storage),
        "t.element_size()": t.element_size(),
        "storage.device": str(storage.device),
        "storage.data_ptr() == t.data_ptr()": storage.data_ptr() == t.data_ptr(),
        "storage.resizable()": storage.resizable(),
        # Four bytes per float32, least significant byte first on this machine.
        "first element as bytes": as_bytes[: t.element_size()],
        "same bytes read as int32": bits,
        "hex of 1.0f": hex(bits[0].item()),
        "set_(storage, 1, (count // 2,), (2,))": every_other,
        "shares storage with t": _shares(every_other, t),
        "torch.UntypedStorage(8).nbytes()": fresh.nbytes(),
        "storage.clone() is a new buffer": copy.data_ptr() != storage.data_ptr(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(untyped_storage())
