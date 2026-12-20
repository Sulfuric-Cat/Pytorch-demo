"""Read-only and read-write mappings

From torch-tour tensordict/04, Memory-mapped storage and import/export. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t04_storage.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import tensordict
import torch


def mapping_modes(mode: str = "r") -> dict[str, Any]:
    """`mode="r"` maps copy-on-write: writes stay in this process. `"r+"` writes the file.

    The default for a writable directory is "r+", so an in-place op on a
    loaded leaf changes the dataset on disk. Load with "r" when the data must
    not change, for example a dataset shared by several experiments.
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "data"
        tensordict.TensorDict(x=torch.zeros(5), batch_size=[5]).memmap(root)
        loaded = tensordict.TensorDict.load_memmap(root, mode=mode)
        loaded["x"].add_(1)
        seen_here = loaded["x"].tolist()
        # Drop the mapping before reading the file again (and before the
        # temporary folder is deleted, which Windows refuses for open files).
        del loaded
        on_disk = tensordict.load_memmap(root)["x"].tolist()
    return {"mode": mode, "after add_(1) in this process": seen_here, "file content": on_disk}


if __name__ == "__main__":
    from pprint import pprint

    pprint(mapping_modes())
