"""fork_rng: random code that leaves no trace

From torch-tour core/07, Random numbers and reproducibility. Runs on its own; needs torch.

Generated from src/torch_tour/core/t07_random.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def fork_rng_isolation(seed: int = 1, n: int = 3) -> dict[str, Any]:
    """Run random code inside `torch.random.fork_rng()` without moving the global stream.

    Evaluation code or a debugging probe in the middle of training should not
    change what training samples next. fork_rng saves the global state on entry
    and restores it on exit (for the CPU and, when present, every accelerator).
    """
    saved = torch.get_rng_state()
    try:
        torch.manual_seed(seed)
        undisturbed = torch.rand(n)

        torch.manual_seed(seed)
        with torch.random.fork_rng():
            # Reseeding and sampling in here is invisible outside.
            torch.manual_seed(12345)
            inside = torch.rand(n)
        with_fork = torch.rand(n)

        torch.manual_seed(seed)
        torch.manual_seed(12345)
        torch.rand(n)
        without_fork = torch.rand(n)
        return {
            "next numbers, nothing in between": undisturbed,
            "drawn inside fork_rng": inside,
            "next numbers after the fork_rng block": with_fork,
            "stream untouched by the block": bool(torch.equal(undisturbed, with_fork)),
            "same code without fork_rng": without_fork,
            "stream changed without it": not torch.equal(undisturbed, without_fork),
        }
    finally:
        torch.set_rng_state(saved)


if __name__ == "__main__":
    from pprint import pprint

    pprint(fork_rng_isolation())
