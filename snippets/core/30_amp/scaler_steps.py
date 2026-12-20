"""GradScaler step by step

From torch-tour core/30, Automatic mixed precision. Runs on its own; needs torch.

Generated from src/torch_tour/core/t30_amp.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def scaler_steps(
    init_scale: float = 1024.0, growth_interval: int = 3, inf_at: int = 4, steps: int = 10
) -> dict[str, Any]:
    """The scale -> backward -> unscale_ -> clip -> step -> update sequence, with its numbers.

    GradScaler multiplies the loss by its scale, so every gradient comes out
    scaled. unscale_ divides them back in place (so clipping sees true values)
    and notes whether any is inf or NaN. step skips the optimizer step if so;
    update halves the scale after a skipped step and doubles it after
    `growth_interval` clean ones. A device type with real float16 training
    needs an accelerator; the bookkeeping itself runs on CPU tensors.
    """
    weight = nn.Parameter(torch.ones(3))
    optimizer = torch.optim.SGD([weight], lr=0.1)
    scaler = torch.amp.GradScaler(
        "cpu",
        init_scale=init_scale,
        growth_factor=2.0,
        backoff_factor=0.5,
        growth_interval=growth_interval,
    )
    rows = []
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        # A fake overflow at step `inf_at`, as a float16 forward pass would
        # produce when the scale is too large.
        bad = float("inf") if step == inf_at else 3.0
        loss = (weight * torch.tensor([1.0, 2.0, bad])).sum()
        scale_used = scaler.get_scale()
        scaler.scale(loss).backward()
        scaled_grad = weight.grad.clone()
        scaler.unscale_(optimizer)
        unscaled_grad = weight.grad.clone()
        # Clip between unscale_ and step: on scaled gradients the threshold
        # would mean something different every time the scale changes.
        norm = float(nn.utils.clip_grad_norm_([weight], max_norm=1.0))
        before = weight.detach().clone()
        scaler.step(optimizer)
        scaler.update()
        rows.append(
            {
                "step": step,
                "scale used": scale_used,
                "scaled grad[0]": float(scaled_grad[0]),
                "unscaled grad[0]": float(unscaled_grad[0]),
                "grad norm": norm,
                "optimizer step skipped": bool(torch.equal(before, weight.detach())),
                "scale after update": scaler.get_scale(),
            }
        )
    state = scaler.state_dict()
    restored = torch.amp.GradScaler("cpu")
    restored.load_state_dict(state)
    disabled = torch.amp.GradScaler("cpu", enabled=False)
    loss = torch.tensor(2.0)
    return {
        "rows": rows,
        "state_dict": state,
        "restored scale": restored.get_scale(),
        "restored growth_interval": restored.get_growth_interval(),
        "growth factor, backoff factor": (scaler.get_growth_factor(), scaler.get_backoff_factor()),
        # enabled=False turns every method into a pass-through, so one training
        # loop serves float32 and float16 runs.
        "disabled scaler: is_enabled()": disabled.is_enabled(),
        "disabled scaler: scale(loss) is loss": disabled.scale(loss) is loss,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(scaler_steps())
