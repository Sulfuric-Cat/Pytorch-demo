"""Underflow in a real backward pass, and loss scaling

From torch-tour core/30, Automatic mixed precision. Runs on its own; needs torch.

Generated from src/torch_tour/core/t30_amp.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def underflow_in_backward(loss_factor: float = 1e-6, scale_power: int = 16) -> dict[str, Any]:
    """A float16 forward pass on the CPU whose small gradients round to zero.

    CPU autocast accepts float16 as well as bfloat16, so the problem GPUs have
    can be reproduced here. The tiny `loss_factor` stands in for a loss whose
    gradients are small. The parameters are float32, but the gradient flowing
    back through the float16 matmuls is float16 and underflows before it is
    cast back. Scaling the loss by 2**16 keeps it representable.
    """
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
    x = torch.randn(64, 32, generator=torch.Generator().manual_seed(1))
    scale = 2.0**scale_power

    def gradients(dtype: torch.dtype | None, factor: float) -> dict[str, torch.Tensor]:
        model.zero_grad()
        with torch.autocast("cpu", dtype=dtype or torch.bfloat16, enabled=dtype is not None):
            loss = model(x).float().pow(2).mean() * loss_factor
        (loss * factor).backward()
        # Dividing by the factor in float32 is what GradScaler.unscale_ does.
        return {name: p.grad / factor for name, p in model.named_parameters()}

    reference = gradients(None, 1.0)
    plain = gradients(torch.float16, 1.0)
    scaled = gradients(torch.float16, scale)
    rows = []
    for name, ref in reference.items():
        rows.append(
            {
                "parameter": name,
                "typical |gradient| (float32)": float(ref.abs().median()),
                "zero in float32": float((ref == 0).float().mean()),
                "zero with float16 autocast": float((plain[name] == 0).float().mean()),
                f"zero with float16 and scale 2**{scale_power}": float(
                    (scaled[name] == 0).float().mean()
                ),
                "median relative error with scaling": float(
                    ((scaled[name] - ref).abs() / ref.abs().clamp(min=1e-30)).median()
                ),
            }
        )
    return {"rows": rows, "gradient dtype": _name(plain["0.weight"].dtype)}


if __name__ == "__main__":
    from pprint import pprint

    pprint(underflow_in_backward())
