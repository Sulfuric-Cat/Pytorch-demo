"""Views and shared storage in a checkpoint

From torch-tour core/13, Serialization and interop. Runs on its own; needs torch.

Generated from src/torch_tour/core/t13_serialization.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import io
from typing import Any

import torch


def _save_bytes(obj: Any) -> io.BytesIO:
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    buffer.seek(0)
    return buffer


def views_and_storage(total: int = 1000, view_length: int = 5) -> dict[str, Any]:
    """`torch.save` writes storages, not tensors, and keeps view relationships.

    Saving a big tensor together with a view of it writes the storage once,
    and after loading the two still share memory. Saving the small view
    alone still writes the whole storage behind it; `clone()` first if the
    rest is not wanted.
    """
    big = torch.arange(float(total))
    # A view: no memory of its own, a window into big's storage from element 10.
    small = big[10 : 10 + view_length]
    both = torch.load(_save_bytes({"big": big, "small": small}))
    sizes = {
        "big tensor": _save_bytes(big).getbuffer().nbytes,
        "small view": _save_bytes(small).getbuffer().nbytes,
        # clone() gives the view a storage of exactly its own size.
        "small view .clone()": _save_bytes(small.clone()).getbuffer().nbytes,
        "big + small view together": _save_bytes({"big": big, "small": small}).getbuffer().nbytes,
    }
    loaded_view = torch.load(_save_bytes(small))
    # Written after loading: if the view relationship survived, small sees it.
    both["big"][10] = -1.0
    return {
        "file sizes (bytes)": sizes,
        "facts": {
            "loaded small shares big's storage": both["small"].untyped_storage().data_ptr()
            == both["big"].untyped_storage().data_ptr(),
            "loaded small.storage_offset()": both["small"].storage_offset(),
            "loaded small[0] after loaded big[10] = -1": float(both["small"][0]),
            "storage bytes behind a reloaded small view": loaded_view.untyped_storage().nbytes(),
            "storage bytes it needs": view_length * 4,
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(views_and_storage())
