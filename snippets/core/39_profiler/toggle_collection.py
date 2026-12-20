"""Profile only part of a region, and manual start and stop

From torch-tour core/39, Profiler. Runs on its own; needs torch.

Generated from src/torch_tour/core/t39_profiler.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.profiler import ProfilerActivity, profile


def toggle_collection(size: int = 64) -> dict[str, Any]:
    """Pause and resume collection inside one profile, or drive it without `with`."""
    a = torch.randn(size, size)
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        torch.mm(a, a)
        # Switch recording off around code you do not care about (data loading,
        # logging), so that it neither costs overhead nor clutters the table.
        prof.toggle_collection_dynamic(False, [ProfilerActivity.CPU])
        torch.linalg.svd(a)
        prof.toggle_collection_dynamic(True, [ProfilerActivity.CPU])
        torch.fft.fft(a)
    names = {e.key for e in prof.key_averages()}

    # start() and stop() do what the with-statement does, for code where the
    # region to profile does not fit into one block (callbacks, notebooks).
    manual = profile(activities=[ProfilerActivity.CPU])
    manual.start()
    torch.mm(a, a)
    manual.stop()
    return {
        "aten::mm recorded": "aten::mm" in names,
        "aten::linalg_svd recorded (collection was off)": "aten::linalg_svd" in names,
        "aten::fft_fft recorded": "aten::fft_fft" in names,
        "manual start/stop recorded": sorted(e.key for e in manual.key_averages())[:3],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(toggle_collection())
