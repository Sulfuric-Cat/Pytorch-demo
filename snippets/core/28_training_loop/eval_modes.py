"""train() and eval(), no_grad and inference_mode

From torch-tour core/28, Training loop, live curves and TensorBoard. Runs on its own; needs torch.

Generated from src/torch_tour/core/t28_training_loop.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def eval_modes() -> dict[str, Any]:
    """Two independent switches that are easy to mix up.

    `model.train()` / `model.eval()` change how layers behave (Dropout,
    BatchNorm). `torch.no_grad()` / `torch.inference_mode()` change whether
    autograd records the computation. Evaluation needs both: eval() for
    correct numbers, no_grad for speed and memory.
    """
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Dropout(0.5))
    x = torch.randn(16, 4)
    out: dict[str, Any] = {}

    model.train()
    out["train(): two passes give the same output"] = bool(torch.equal(model(x), model(x)))
    out["train(): children are in training mode"] = all(m.training for m in model.modules())
    mean_before = model[1].running_mean.clone()
    model(x)
    # In train mode BatchNorm normalises with the batch's own statistics and
    # updates its running averages as a side effect of the forward pass.
    out["train(): forward changed BatchNorm.running_mean"] = not torch.equal(
        mean_before, model[1].running_mean
    )

    model.eval()  # the same as model.train(False)
    out["eval(): two passes give the same output"] = bool(torch.equal(model(x), model(x)))
    mean_before = model[1].running_mean.clone()
    model(x)
    out["eval(): forward changed BatchNorm.running_mean"] = not torch.equal(
        mean_before, model[1].running_mean
    )
    # eval() does not stop autograd: this output still carries a graph.
    out["eval() alone: output.requires_grad"] = model(x).requires_grad

    with torch.no_grad():
        y = model(x)
    out["no_grad: output.requires_grad"] = y.requires_grad
    out["no_grad: output.is_inference()"] = y.is_inference()

    with torch.inference_mode():
        z = model(x)
    out["inference_mode: output.requires_grad"] = z.requires_grad
    # Stricter than no_grad: the result is marked and can never enter a graph
    # later, which lets PyTorch skip version counters and view tracking.
    out["inference_mode: output.is_inference()"] = z.is_inference()
    scale = model[0].weight.sum()
    try:
        # d(scale * z)/d(scale) = z, so autograd has to keep z for the backward pass.
        (scale * z).sum().backward()
        out["inference tensor used in a later graph"] = "worked"
    except RuntimeError as err:
        out["inference tensor used in a later graph"] = str(err).split(".")[0]
    # A no_grad result is an ordinary tensor and may be used in a graph afterwards.
    (scale * y).sum().backward()
    out["no_grad tensor used in a later graph"] = "worked"
    # Both also work as decorators, as on `evaluate` in this module.
    out["grad mode restored afterwards"] = torch.is_grad_enabled()
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(eval_modes())
