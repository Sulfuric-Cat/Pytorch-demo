"""ITT: annotations for Intel VTune

From torch-tour core/39, Profiler. Runs on its own; needs torch.

Generated from src/torch_tour/core/t39_profiler.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

from torch.profiler import itt


class Unavailable(RuntimeError):
    """A feature cannot run on this machine. `reason` says why, `fix` how to enable it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(reason if not fix else f"{reason} {fix}")
        self.reason = reason
        self.fix = fix


def itt_annotations() -> dict[str, Any]:
    """Mark ranges that Intel VTune shows on its timeline.

    The calls are cheap no-ops unless the process runs under VTune, so they can
    stay in production code. Nothing can be read back from Python.
    """
    if not itt.is_available():
        raise Unavailable(
            "This build of torch has no ITT support.",
            "ITT is compiled into the x86 Linux and Windows builds.",
        )
    # range_push and range_pop must be balanced; the context manager form cannot
    # get that wrong, even when the body raises.
    depth_pushed = itt.range_push("data loading")
    depth_popped = itt.range_pop()
    with itt.range("training step {}", 1):
        itt.mark("checkpoint saved")
    return {
        "itt.is_available()": True,
        "range_push returned": str(depth_pushed),
        "range_pop returned": str(depth_popped),
        "where the output goes": "to Intel VTune, when the process runs under it",
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(itt_annotations())
