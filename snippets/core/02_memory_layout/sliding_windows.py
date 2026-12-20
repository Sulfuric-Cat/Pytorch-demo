"""as_strided and unfold: sliding windows without copying

From torch-tour core/02, Storage, views, strides and memory layout. Runs on its own; needs torch.

Generated from src/torch_tour/core/t02_memory_layout.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def _shares(a: torch.Tensor, b: torch.Tensor) -> bool:
    """True when both tensors are headers over the same storage."""
    # Comparing the storages' addresses is the public way to ask this question.
    # `a.data_ptr()` would not do: a slice starts at a different address although
    # it lives in the same buffer.
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def sliding_windows(length: int = 8, window: int = 3, step: int = 1) -> dict[str, Any]:
    """Overlapping windows of a signal as a 2-D view of the same storage.

    `as_strided` sets size and strides by hand. It is the escape hatch behind
    every other view op. It only checks that the view stays inside the storage,
    so a wrong stride gives wrong numbers rather than an error; prefer `unfold`,
    which computes the same view from a window size and a step.
    """
    signal = torch.arange(length, dtype=torch.float32)
    count = (length - window) // step + 1
    # Row r starts `step` slots after row r-1; inside a row elements are adjacent.
    windows = torch.as_strided(signal, size=(count, window), stride=(step, 1))
    unfolded = signal.unfold(0, window, step)

    # Writing through overlapping windows is a trap: nothing checks that the
    # windows share slots, so each slot is updated once per window containing it.
    counter = torch.zeros(length)
    torch.as_strided(counter, (count, window), (step, 1)).add_(1)
    return {
        "signal": signal,
        "as_strided(signal, (count, window), (step, 1))": windows,
        "equals signal.unfold(0, window, step)": torch.equal(windows, unfolded),
        "shares storage": _shares(windows, signal),
        "elements in the view": windows.numel(),
        "elements in storage": signal.numel(),
        "moving average from the view": windows.mean(dim=1),
        "zeros(length) after add_(1) through its windows": counter,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(sliding_windows())
