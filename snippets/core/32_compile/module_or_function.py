"""Compiling a module: torch.compile(module) versus module.compile()

From torch-tour core/32, torch.compile. Runs on its own; needs torch.

Generated from src/torch_tour/core/t32_compile.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch._dynamo
import torch._inductor
from torch import nn


def module_or_function() -> dict[str, Any]:
    """The three ways to apply the compiler and what each returns."""
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    x = torch.randn(3, 4)
    try:
        # 1. Wrapping returns a new OptimizedModule that holds the original.
        wrapped = torch.compile(model, backend="eager")
        out_wrapped = wrapped(x)

        # 2. Module.compile() compiles in place: same object, same state_dict keys.
        inplace = nn.Linear(4, 2)
        inplace.load_state_dict(model.state_dict())
        inplace.compile(backend="eager")
        out_inplace = inplace(x)

        # 3. As a decorator on a function. torch.compiler.compile is the same function.
        @torch.compiler.compile(backend="eager")
        def affine(t: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.linear(t, model.weight, model.bias)

        out_function = affine(x)
    finally:
        torch.compiler.reset()
    expected = model(x)
    return {
        "type(torch.compile(model))": type(wrapped).__name__,
        "wrapped._orig_mod is model": wrapped._orig_mod is model,
        # The prefix matters when a checkpoint is saved from the wrapper and
        # loaded into a plain module: save wrapped._orig_mod.state_dict() instead.
        "wrapped.state_dict() keys": list(wrapped.state_dict()),
        "type after model.compile()": type(inplace).__name__,
        "in-place state_dict() keys": list(inplace.state_dict()),
        "all three equal eager": bool(
            torch.allclose(out_wrapped, expected)
            and torch.allclose(out_inplace, expected)
            and torch.allclose(out_function, expected)
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(module_or_function())
