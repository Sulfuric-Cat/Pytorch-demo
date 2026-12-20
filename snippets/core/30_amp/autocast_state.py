"""Where autocast is on, and with which dtype

From torch-tour core/30, Automatic mixed precision. Runs on its own; needs torch.

Generated from src/torch_tour/core/t30_amp.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import threading
import warnings
from typing import Any

import torch


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def autocast_state() -> dict[str, Any]:
    """The queries that tell code whether it is inside an autocast region.

    autocast is a context manager (and decorator) whose state is per device
    type and per thread. These queries let library code adapt to it.
    """
    out: dict[str, Any] = {}
    # "Available" means autocast supports the device type, not that this
    # machine has such a device: it is True for "cuda" on a CPU-only build.
    for kind in ("cpu", "cuda", "xpu", "mps", "meta"):
        out[f"is_autocast_available({kind!r})"] = torch.amp.is_autocast_available(kind)
    for kind in ("cpu", "cuda"):
        out[f"get_autocast_dtype({kind!r}) outside"] = _name(torch.get_autocast_dtype(kind))
    out["is_autocast_enabled('cpu') outside"] = torch.is_autocast_enabled("cpu")

    with torch.autocast("cpu", dtype=torch.bfloat16):
        out["is_autocast_enabled('cpu') inside"] = torch.is_autocast_enabled("cpu")
        # Without an argument the query is about CUDA, kept for old code:
        # inside a CPU region it still says False.
        out["is_autocast_enabled() inside a CPU region"] = torch.is_autocast_enabled()
        out["is_autocast_cache_enabled() inside"] = torch.is_autocast_cache_enabled()
        with torch.autocast("cpu", enabled=False):
            out["nested enabled=False: is_autocast_enabled('cpu')"] = torch.is_autocast_enabled(
                "cpu"
            )
        out["back in the outer region"] = torch.is_autocast_enabled("cpu")

        # The state is thread-local: a thread started inside the region does
        # not inherit it (this is why DataParallel replicas need their own).
        seen: dict[str, bool] = {}
        worker = threading.Thread(target=lambda: seen.update(on=torch.is_autocast_enabled("cpu")))
        worker.start()
        worker.join()
        out["is_autocast_enabled('cpu') in a new thread"] = seen["on"]

    # An unsupported dtype does not raise: autocast warns and switches itself off.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with torch.autocast("cpu", dtype=torch.float64):
            out["dtype=float64 requested: enabled"] = torch.is_autocast_enabled("cpu")
    out["warning"] = str(caught[0].message).splitlines()[0] if caught else ""
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(autocast_state())
