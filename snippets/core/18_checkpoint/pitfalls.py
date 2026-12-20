"""Pitfalls: inputs without grad, randomness, side effects

From torch-tour core/18, Gradient checkpointing. Runs on its own; needs torch.

Generated from src/torch_tour/core/t18_checkpoint.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def _error(fn: Callable[[], Any]) -> str:
    """Call `fn` and return the error it raises as text, exactly as torch words it."""
    try:
        fn()
    except Exception as err:
        return f"{type(err).__name__}: {err}"
    return "no error"


def pitfalls() -> dict[str, Any]:
    """Three ways checkpointing changes results, each measured.

    All three follow from the same fact: the function runs again during
    backward, and (in the reentrant variant) the first run is not recorded.
    """
    torch.manual_seed(0)
    layer = nn.Linear(3, 3)
    data = torch.randn(2, 3)

    # 1. The reentrant variant runs the forward under no_grad and reconnects the
    #    graph through the inputs. Data does not require grad, so for the FIRST
    #    layer of a model nothing connects, and its weights get no gradient.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = checkpoint(layer, data, use_reentrant=True)
    with_grad = data.clone().requires_grad_()
    no_grad_input = {
        "reentrant: warning": str(caught[0].message) if caught else "no warning",
        "reentrant: output.requires_grad": out.requires_grad,
        "non-reentrant: output.requires_grad": checkpoint(
            layer, data, use_reentrant=False
        ).requires_grad,
        # It also supports backward() only, not autograd.grad or inputs=:
        # parameters get their gradient as a side effect of an inner backward().
        "reentrant with torch.autograd.grad": _error(
            lambda: torch.autograd.grad(
                checkpoint(layer, with_grad, use_reentrant=True).sum(), with_grad
            )
        ),
    }

    # 2. Randomness. The recomputation must draw the same dropout mask as the
    #    forward pass, so checkpoint saves and restores the RNG state around it
    #    (preserve_rng_state=True). Switching that off makes the mask differ.
    drop = nn.Dropout(0.5)
    randomness = {}
    for preserve in (True, False):
        torch.manual_seed(0)
        x = torch.ones(1000, requires_grad=True)
        out = checkpoint(
            lambda inp: drop(inp) * inp, x, use_reentrant=False, preserve_rng_state=preserve
        )
        kept = out.detach() != 0
        out.sum().backward()
        # d/dx of mask·2x·x is non-zero exactly where the forward mask kept x.
        randomness[f"preserve_rng_state={preserve}: gradient matches the forward mask"] = bool(
            torch.equal(x.grad != 0, kept)
        )

    # 3. Side effects happen twice: Python counters, logging, and BatchNorm's
    #    running statistics, which are updated by the recomputation as well.
    norm = nn.BatchNorm1d(3)
    calls = []

    def with_side_effects(inp: torch.Tensor) -> torch.Tensor:
        calls.append("called")
        return norm(inp)

    out = checkpoint(with_side_effects, data.clone().requires_grad_(), use_reentrant=False)
    after_forward = (len(calls), int(norm.num_batches_tracked))
    out.sum().backward()
    return {
        "inputs that do not require grad": no_grad_input,
        "randomness": randomness,
        "side effects": {
            "(function calls, BatchNorm batches tracked) after forward": after_forward,
            "after backward": (len(calls), int(norm.num_batches_tracked)),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(pitfalls())
