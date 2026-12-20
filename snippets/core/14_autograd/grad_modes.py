"""Grad modes compared

From torch-tour core/14, Autograd mechanics and the graph. Runs on its own; needs torch.

Generated from src/torch_tour/core/t14_autograd.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def grad_modes() -> list[dict[str, Any]]:
    """Run `x * 2` under every way of switching recording off or on.

    no_grad skips recording; inference_mode additionally marks what it creates
    as inference tensors that can never enter a graph, which lets torch skip
    version counting and view tracking.
    """
    x = torch.ones(2, requires_grad=True)
    rows = []

    def probe(label: str) -> None:
        y = x * 2
        rows.append(
            {
                "mode": label,
                "is_grad_enabled()": torch.is_grad_enabled(),
                "is_inference_mode_enabled()": torch.is_inference_mode_enabled(),
                "result.requires_grad": y.requires_grad,
                "result.is_inference()": y.is_inference(),
            }
        )

    probe("default")
    with torch.no_grad():
        probe("no_grad()")
        with torch.enable_grad():
            probe("no_grad() > enable_grad()")
    # set_grad_enabled takes the decision as a value, e.g. `training` or `not frozen`.
    with torch.autograd.grad_mode.set_grad_enabled(False):
        probe("set_grad_enabled(False)")
    with torch.inference_mode():
        probe("inference_mode()")
        # Grad mode and inference mode are separate switches: enable_grad cannot
        # undo inference mode, only inference_mode(False) can.
        with torch.enable_grad():
            probe("inference_mode() > enable_grad()")
        with torch.inference_mode(False):
            probe("inference_mode() > inference_mode(False)")

    # All of them also work as decorators, which covers a whole function.
    @torch.no_grad()
    def evaluate() -> None:
        probe("inside a @torch.no_grad() function")

    evaluate()

    previous = torch.is_grad_enabled()
    try:
        # Called as a plain function it changes the mode for the whole thread
        # until someone changes it back: always pair it with a restore.
        torch.set_grad_enabled(False)
        probe("after torch.set_grad_enabled(False) as a function")
    finally:
        torch.set_grad_enabled(previous)
    probe("restored")
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(grad_modes())
