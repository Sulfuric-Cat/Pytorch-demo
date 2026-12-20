"""More constructors: like-functions, raw layouts, asarray and files

From torch-tour core/01, Tensor creation, dtypes and devices. Runs on its own; needs numpy, torch.

Generated from src/torch_tour/core/t01_tensor_creation.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def more_constructors(fill: float = 2.5) -> dict[str, Any]:
    """The constructors not in the gallery, each with the detail that trips people up."""
    ints = torch.arange(3)
    base = torch.arange(6.0).reshape(2, 3)
    array = np.arange(4.0)
    shared = torch.asarray(array)
    copied = torch.asarray(array, copy=True)
    # Changing the array afterwards shows which of the two shares its memory.
    array[0] = 99.0
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "values.bin"
        np.arange(5, dtype=np.float32).tofile(path)
        # from_file maps the file rather than reading it. With shared=False the
        # mapping is private: the tensor's own writes stay in memory, but it can
        # still see later changes to the file, so the values are copied out now.
        from_disk = torch.from_file(str(path), size=5, dtype=torch.float32).tolist()
        # shared=True maps the file: writes to the tensor land in the file.
        mapped = torch.from_file(str(path), shared=True, size=5, dtype=torch.float32)
        mapped[0] = 42.0
        del mapped
        written_back = float(np.fromfile(path, dtype=np.float32)[0])
    return {
        # *_like copies shape, dtype and device from its argument, including an
        # integer dtype: the fill value is then truncated, not promoted.
        f"full_like(int tensor, {fill})": torch.full_like(ints, fill).tolist(),
        "ones_like(int tensor).dtype": _name(torch.ones_like(ints).dtype),
        "empty_like(base): same shape, values undefined": tuple(torch.empty_like(base).shape),
        # empty_strided sets the memory layout directly; (1, 2) strides on a 2x3
        # tensor make it column-major, so it is not contiguous.
        "empty_strided((2, 3), (1, 2)).stride()": torch.empty_strided((2, 3), (1, 2)).stride(),
        # empty_permuted gives the logical shape, with dimensions laid out in memory
        # in the order given: (0, 2, 1) puts the last dimension before the middle one.
        "empty_permuted((2, 3, 4), (0, 2, 1)).stride()": torch.empty_permuted(
            (2, 3, 4), (0, 2, 1)
        ).stride(),
        # asarray follows the NumPy/array-API rule: share when possible, copy on request.
        "asarray(ndarray) sees the later change": shared[0].item() == 99.0,
        "asarray(ndarray, copy=True) sees it": copied[0].item() == 99.0,
        "asarray(tensor) is the same object": torch.asarray(base) is base,
        "scalar_tensor(3)": repr(torch.scalar_tensor(3)),
        "from_file(...) values": from_disk,
        "from_file(shared=True): file now starts with": written_back,
        "get_default_device()": str(torch.get_default_device()),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(more_constructors())
