"""What the context manager does, by hand

From torch-tour core/30, Automatic mixed precision. Runs on its own; needs torch.

Generated from src/torch_tour/core/t30_amp.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def under_the_hood() -> dict[str, Any]:
    """`torch.autocast.__enter__` and `__exit__` written out with the low-level setters.

    Seeing the steps explains the behaviour: entering saves and sets four
    pieces of thread-local state and counts the nesting depth; leaving the
    outermost region empties the cache of casted weights. Use the context
    manager in real code: it also restores everything when an error escapes.
    """
    a = torch.randn(4, 4, generator=torch.Generator().manual_seed(0))
    saved = (
        torch.is_autocast_enabled("cpu"),
        torch.get_autocast_dtype("cpu"),
        torch.is_autocast_cache_enabled(),
    )
    steps: list[dict[str, Any]] = []
    # --- __enter__ ---
    torch.set_autocast_enabled("cpu", True)
    torch.set_autocast_dtype("cpu", torch.bfloat16)
    depth = torch.autocast_increment_nesting()
    torch.set_autocast_cache_enabled(True)
    try:
        steps.append(
            {
                "where": "after the four setters",
                "nesting depth": depth,
                "mm output dtype": _name((a @ a).dtype),
            }
        )
    finally:
        # --- __exit__ ---
        depth = torch.autocast_decrement_nesting()
        if depth == 0:
            # Only the outermost exit drops the cached low-precision weights.
            torch.clear_autocast_cache()
        torch.set_autocast_enabled("cpu", saved[0])
        torch.set_autocast_dtype("cpu", saved[1])
        torch.set_autocast_cache_enabled(saved[2])
    steps.append(
        {
            "where": "after restoring",
            "nesting depth": depth,
            "mm output dtype": _name((a @ a).dtype),
        }
    )
    return {
        "steps": steps,
        "state restored": (
            torch.is_autocast_enabled("cpu"),
            torch.get_autocast_dtype("cpu"),
            torch.is_autocast_cache_enabled(),
        )
        == saved,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(under_the_hood())
