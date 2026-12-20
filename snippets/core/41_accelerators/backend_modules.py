"""What each backend module reports here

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


def backend_modules() -> list[dict[str, Any]]:
    """The queries of torch.cuda, torch.mps and torch.xpu that are safe on any machine.

    They never initialize a device runtime, so they can be called before forking
    worker processes and on machines without the hardware.
    """
    rows = []
    for name, module, built in (
        ("cuda", torch.cuda, torch.backends.cuda.is_built()),
        ("mps", torch.mps, torch.backends.mps.is_built()),
        ("xpu", torch.xpu, torch.xpu._is_compiled()),
    ):
        rows.append(
            {
                "module": f"torch.{name}",
                "compiled into this build": built,
                "is_available()": module.is_available(),
                "device_count()": module.device_count(),
                # CUDA and XPU start their runtime lazily, on first real use.
                "is_initialized()": _ask(module.is_initialized)
                if hasattr(module, "is_initialized")
                else "n/a",
                "is the current accelerator": str(torch.accelerator.current_accelerator()) == name,
            }
        )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(backend_modules())
