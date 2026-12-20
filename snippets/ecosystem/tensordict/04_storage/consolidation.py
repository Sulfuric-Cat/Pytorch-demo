"""consolidate: all leaves in one buffer

From torch-tour tensordict/04, Memory-mapped storage and import/export. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t04_storage.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import pickle
import tempfile
import time
from pathlib import Path
from typing import Any

import tensordict
import torch


def consolidation(leaves: int = 200, rows: int = 64) -> dict[str, Any]:
    """Pickling, sending or moving a tensordict of many small leaves costs one operation per leaf.

    consolidate() copies the leaves into one storage and returns views of
    it. Pickle (used by multiprocessing queues and DataLoader workers) then
    serialises one buffer. consolidate(filename=...) puts that buffer in a
    file that from_consolidated reads back.
    """
    g = torch.Generator().manual_seed(0)
    td = tensordict.TensorDict(
        {f"leaf{i}": torch.randn(rows, generator=g) for i in range(leaves)}, batch_size=[rows]
    )
    packed = td.consolidate()
    timings, sizes = {}, {}
    for name, obj in (("plain", td), ("consolidated", packed)):
        start = time.perf_counter()
        for _ in range(5):
            blob = pickle.dumps(obj)
        timings[name] = (time.perf_counter() - start) / 5 * 1e3
        sizes[name] = len(blob)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "td.bin"
        td.consolidate(filename=path)
        restored = tensordict.from_consolidated(path)
        same = bool((restored == td).all())
        del restored
    return {
        "is_consolidated() before / after": (td.is_consolidated(), packed.is_consolidated()),
        # A consolidated tensordict is locked: its views must stay in the buffer.
        "consolidated is locked": packed.is_locked,
        "leaves share one storage": len({v.untyped_storage().data_ptr() for v in packed.values()})
        == 1,
        "pickle milliseconds": {k: round(v, 3) for k, v in timings.items()},
        "pickle bytes": sizes,
        "from_consolidated(file) equals the original": same,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(consolidation())
