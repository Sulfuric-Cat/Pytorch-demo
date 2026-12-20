"""Understanding CUDA memory usage: allocation history

From torch-tour core/41, Accelerators and device memory. Runs on its own; needs torch.

Generated from src/torch_tour/core/t41_accelerators.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import torch


def cuda_memory_history(megabytes: int = 8) -> dict[str, Any]:
    """Record every allocation with its stack trace and save a snapshot file.

    The file is what you drag into https://docs.pytorch.org/memory_viz to see
    which line of code owns which block over time: the tool for "where did my
    GPU memory go".
    """
    memory = torch.cuda.memory
    # max_entries bounds the history; without it a long run records forever.
    memory._record_memory_history(max_entries=10_000)
    try:
        a = torch.empty(megabytes * 2**20, dtype=torch.uint8, device="cuda")
        b = a.float().mean()
        del a
        snapshot = memory._snapshot()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "snapshot.pickle"
            memory._dump_snapshot(str(path))
            size = path.stat().st_size
    finally:
        # enabled=None switches recording off again; it is process-wide.
        memory._record_memory_history(enabled=None)
    traces = snapshot["device_traces"][0]
    return {
        "segments": len(snapshot["segments"]),
        "trace entries on device 0": len(traces),
        "actions seen": sorted({t["action"] for t in traces}),
        "snapshot file bytes": size,
        "mean of the tensor": b.item(),
        "how to view": "open https://docs.pytorch.org/memory_viz and drop the pickle file",
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(cuda_memory_history())
