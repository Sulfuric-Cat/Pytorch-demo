"""torch.accelerator: one API for every device type

From torch-tour core/41, Accelerators and device memory. Runs on its own; needs torch.

Generated from src/torch_tour/core/t41_accelerators.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch


def _ask(call: Callable[[], Any]) -> str:
    """The result of a query, or the error it raises, as text. Lets one table show
    both what an accelerator machine reports and how a CPU machine refuses."""
    try:
        return str(call())
    except Exception as err:
        first = str(err).strip().splitlines()[0] if str(err).strip() else ""
        return f"{type(err).__name__}: {first[:90]}"


def accelerator_queries() -> list[dict[str, Any]]:
    """Every torch.accelerator query, with what it answers on this machine.

    Three of them are safe everywhere and are what portable code branches on. The
    rest address a device, so they raise a RuntimeError when there is none: guard
    them with is_available() instead of catching the error.
    """
    acc = torch.accelerator
    # (call as you would write it, function, what it tells you on an accelerator)
    queries: list[tuple[str, Callable[[], Any], str]] = [
        ("is_available()", acc.is_available, "built in, driver present, a device visible"),
        (
            "current_accelerator()",
            acc.current_accelerator,
            "device type this build was compiled for (cuda, mps, xpu, mtia) or None",
        ),
        (
            "current_accelerator(check_available=True)",
            # The plain call only knows the build; this one also checks the machine.
            lambda: acc.current_accelerator(check_available=True),
            "the same, but None when no such device is usable right now",
        ),
        ("device_count()", acc.device_count, "number of devices of that type"),
        ("current_device_index()", acc.current_device_index, "index new tensors go to"),
        (
            "get_device_capability()",
            lambda: sorted(str(d) for d in acc.get_device_capability()["supported_dtypes"]),
            "dtypes the device can allocate (MPS has no float64, for example)",
        ),
        (
            "get_memory_info()",
            acc.get_memory_info,
            "(free, total) bytes of the device, across all processes",
        ),
        ("memory_allocated()", acc.memory_allocated, "bytes held by live tensors"),
        ("memory_reserved()", acc.memory_reserved, "bytes the caching allocator holds"),
        ("max_memory_allocated()", acc.max_memory_allocated, "peak of memory_allocated"),
        ("max_memory_reserved()", acc.max_memory_reserved, "peak of memory_reserved"),
        ("len(memory_stats())", lambda: len(acc.memory_stats()), "allocator counters"),
        ("current_stream()", acc.current_stream, "the queue operations are submitted to"),
        ("synchronize()", acc.synchronize, "wait until the device has finished its queue"),
    ]
    return [
        {"torch.accelerator.": name, "here": _ask(call), "what it reports": meaning}
        for name, call, meaning in queries
    ]


if __name__ == "__main__":
    from pprint import pprint

    pprint(accelerator_queries())
