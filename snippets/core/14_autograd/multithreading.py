"""Single-threaded backward

From torch-tour core/14, Autograd mechanics and the graph. Runs on its own; needs torch.

Generated from src/torch_tour/core/t14_autograd.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import threading
from typing import Any

import torch


def multithreading() -> dict[str, Any]:
    """Switch the engine's worker threads off for a deterministic backward order.

    With accelerators the engine runs one worker thread per device, so hooks and
    custom Functions may run off the calling thread. Disabling multithreading
    keeps everything on the caller's thread, which makes debuggers, profilers
    and thread-local state behave.
    """
    w = torch.ones(3, requires_grad=True)
    seen: dict[str, bool] = {}

    def run(label: str) -> None:
        caller = threading.get_ident()
        h = w * 2
        h.register_hook(lambda _g: seen.__setitem__(label, threading.get_ident() == caller))
        h.sum().backward()

    before = torch.autograd.is_multithreading_enabled()
    run("hook ran on the calling thread (default)")
    with torch.autograd.grad_mode.set_multithreading_enabled(False):
        inside = torch.autograd.is_multithreading_enabled()
        run("hook ran on the calling thread (multithreading off)")
    return {
        "is_multithreading_enabled() by default": before,
        "inside set_multithreading_enabled(False)": inside,
        "restored afterwards": torch.autograd.is_multithreading_enabled(),
        # A CPU-only graph runs on the calling thread in both cases; worker
        # threads only appear for nodes that live on an accelerator.
        **seen,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(multithreading())
