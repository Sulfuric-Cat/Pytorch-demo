"""Uninitialized memory and the cuDNN flags

From torch-tour core/07, Random numbers and reproducibility. Runs on its own; needs torch.

Generated from src/torch_tour/core/t07_random.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def uninitialized_memory() -> dict[str, Any]:
    """What `torch.empty` holds in deterministic mode, and the two cuDNN switches.

    `torch.empty` returns whatever bytes were in the allocation. Code that
    accidentally reads them behaves differently on every run, so deterministic
    mode fills such memory with a recognizable value instead (at some cost).
    """
    saved_mode = torch.get_deterministic_debug_mode()
    saved_fill = torch.utils.deterministic.fill_uninitialized_memory
    try:
        torch.use_deterministic_algorithms(True)
        filled_float = torch.empty(3)
        filled_int = torch.empty(3, dtype=torch.int32)
        resized = torch.empty(0).resize_(3)
        # Opting out keeps deterministic algorithms but skips the fill, for
        # programs that are sure they never read uninitialized values.
        torch.utils.deterministic.fill_uninitialized_memory = False
        unfilled = torch.empty(3)
    finally:
        torch.utils.deterministic.fill_uninitialized_memory = saved_fill
        torch.set_deterministic_debug_mode(saved_mode)
    return {
        "fill_uninitialized_memory default": saved_fill,
        # Floats become NaN so that any use poisons the result visibly.
        "deterministic: torch.empty(3)": filled_float,
        # Integers become the largest value of the dtype.
        "deterministic: torch.empty(3, dtype=int32)": filled_int,
        "deterministic: torch.empty(0).resize_(3)": resized,
        # Whatever the allocator handed out: may differ on every run.
        "with fill_uninitialized_memory=False: torch.empty(3)": str(unfilled.tolist()),
        # cuDNN flags only act on CUDA convolutions; reading them is safe anywhere.
        # deterministic=True restricts cuDNN to deterministic convolution algorithms.
        "torch.backends.cudnn.deterministic": torch.backends.cudnn.deterministic,
        # benchmark=True times several algorithms per input shape and keeps the
        # fastest: quicker, but the choice can differ between runs.
        "torch.backends.cudnn.benchmark": torch.backends.cudnn.benchmark,
        "torch.backends.cudnn.is_available()": torch.backends.cudnn.is_available(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(uninitialized_memory())
