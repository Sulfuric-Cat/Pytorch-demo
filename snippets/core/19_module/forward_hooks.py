"""Forward hooks: observe or change a call without editing the model

From torch-tour core/19, Module anatomy, containers and hooks. Runs on its own; needs torch.

Generated from src/torch_tour/core/t19_module.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def forward_hooks(scale: float = 0.0, seed: int = 0) -> dict[str, Any]:
    """Pre-hooks see and may replace the inputs; forward hooks the output.

    Hooks are how activations are captured for debugging, feature extraction
    and visualisation. They run only when the module is *called* (`layer(x)`),
    not when `layer.forward(x)` is invoked directly.
    """
    g = torch.Generator().manual_seed(seed)
    model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
    with torch.no_grad():
        # A large negative bias makes the raw output negative for any input, so
        # the effect of the clamping hook below cannot be missed.
        model[2].bias.fill_(-10.0)
    x = torch.randn(2, 3, generator=g)
    log: list[str] = []
    captured: dict[str, torch.Tensor] = {}

    def pre(module: nn.Module, args: tuple) -> tuple | None:
        log.append(f"pre-hook: input shape {tuple(args[0].shape)}")
        # Returning a tuple replaces the positional inputs; None keeps them.
        return (args[0] * scale,) if scale else None

    def capture(module: nn.Module, args: tuple, output: torch.Tensor) -> None:
        # Detach: keeping the graph alive would hold every intermediate in memory.
        captured["relu"] = output.detach()

    def with_kwargs(module, args, kwargs, output):
        log.append(f"with_kwargs hook: kwargs {sorted(kwargs)}")
        # A forward hook that returns a value replaces the module's output.
        return output.clamp(min=0)

    def always(module: nn.Module, args: tuple, output: Any) -> None:
        log.append(f"always_call hook ran, output is {type(output).__name__}")

    handles = [
        model[0].register_forward_pre_hook(pre),
        model[1].register_forward_hook(capture),
        model[2].register_forward_hook(with_kwargs, with_kwargs=True),
    ]
    hooked = model(x)
    # Calling .forward() directly bypasses __call__, and with it this module's
    # hooks: the unclamped (negative) output comes back.
    direct = model[2].forward(captured["relu"])
    for handle in handles:
        handle.remove()

    class Fails(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            raise ValueError("forward failed")

    failing = Fails()
    # always_call=True runs the hook even when forward raises: the place for
    # cleanup such as stopping a timer or releasing a resource.
    handle = failing.register_forward_hook(always, always_call=True)
    try:
        failing(x)
    except ValueError as err:
        log.append(f"caller still sees the error: {err}")
    handle.remove()

    return {
        "log": log,
        "captured ReLU output shape": tuple(captured["relu"].shape),
        # Changes with `scale`: the pre-hook rescaled what the first layer received.
        "captured ReLU output mean": float(captured["relu"].mean()),
        "layer.forward(h) skips the hook: output is negative": bool((direct < 0).all()),
        "model(x): output was clamped by the hook": bool((hooked >= 0).all()),
        "hooks left after remove()": len(model[0]._forward_pre_hooks)
        + len(model[1]._forward_hooks)
        + len(model[2]._forward_hooks),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(forward_hooks())
