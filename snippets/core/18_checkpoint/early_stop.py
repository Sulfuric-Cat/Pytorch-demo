"""Early stop: recompute only as far as needed

From torch-tour core/18, Gradient checkpointing. Runs on its own; needs torch.

Generated from src/torch_tour/core/t18_checkpoint.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop


def early_stop() -> dict[str, Any]:
    """`set_checkpoint_early_stop` and the `early_stop` argument.

    The function is exp → sin → ·2. Backward needs exp's output twice: for
    exp's own derivative and as the input sin saved. The multiplication by a
    constant needs nothing, so the recomputation can stop the moment sin has
    saved its input.
    """
    x = torch.randn(3, generator=torch.Generator().manual_seed(0), requires_grad=True)
    reached: list[str] = []

    def f(inp: torch.Tensor) -> torch.Tensor:
        reached.append("exp")
        a = inp.exp()
        reached.append("sin")
        b = a.sin()
        reached.append("times two")
        c = b * 2
        reached.append("return")
        return c

    def recomputed(make_output: Callable[[], torch.Tensor]) -> list[str]:
        out = make_output()
        reached.clear()
        out.sum().backward()
        return list(reached)

    default = recomputed(lambda: checkpoint(f, x, use_reentrant=False))
    per_call = recomputed(lambda: checkpoint(f, x, use_reentrant=False, early_stop=False))

    def under_context() -> torch.Tensor:
        # The context has to be active during the forward call only; it
        # overrides the argument for every checkpoint inside it.
        with set_checkpoint_early_stop(False):
            return checkpoint(f, x, use_reentrant=False)

    return {
        "lines reached during recomputation (default)": default,
        "with early_stop=False": per_call,
        "under set_checkpoint_early_stop(False)": recomputed(under_context),
        # Code after the stop point does not run a second time. Side effects
        # placed there (logging, counters) therefore happen once, not twice.
        "the function returned during recomputation": "return" in default,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(early_stop())
