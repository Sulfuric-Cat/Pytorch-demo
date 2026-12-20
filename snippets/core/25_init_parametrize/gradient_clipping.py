"""Gradient clipping: by global norm, by value, in two stages

From torch-tour core/25, Initialization, parametrization and pruning. Runs on its own; needs torch.

Generated from src/torch_tour/core/t25_init_parametrize.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def gradient_clipping(
    max_norm: float = 1.0, clip_value: float = 0.05, seed: int = 0
) -> dict[str, Any]:
    """Three ways to bound a gradient before the optimizer step.

    `clip_grad_norm_` rescales all gradients together so their global norm is
    at most `max_norm`: the direction is preserved. `clip_grad_value_` clamps
    each element, which changes the direction. `get_total_norm` plus
    `clip_grads_with_norm_` split the first into two steps, so the norm can be
    computed (or all-reduced across ranks) separately from the scaling.
    """
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 4))
    x = torch.randn(32, 8)

    def fresh_grads() -> list[torch.Tensor]:
        model.zero_grad()
        # A large loss scale makes the gradients big enough to be clipped.
        (50 * model(x).pow(2).mean()).backward()
        return [p.grad.clone() for p in model.parameters()]

    names = [n for n, _ in model.named_parameters()]
    original = fresh_grads()
    returned = nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    by_norm = [p.grad.clone() for p in model.parameters()]
    fresh_grads()
    total = nn.utils.get_total_norm([p.grad for p in model.parameters()])
    nn.utils.clip_grads_with_norm_(model.parameters(), max_norm, total)
    two_stage = [p.grad.clone() for p in model.parameters()]
    fresh_grads()
    nn.utils.clip_grad_value_(model.parameters(), clip_value)
    by_value = [p.grad.clone() for p in model.parameters()]
    flat = lambda gs: torch.cat([g.flatten() for g in gs])  # noqa: E731
    cosine = lambda a, b: float(F.cosine_similarity(flat(a), flat(b), dim=0))  # noqa: E731
    fresh_grads()
    inf_norm = nn.utils.clip_grad_norm_(model.parameters(), 1e9, norm_type=float("inf"))
    model[0].weight.grad[0, 0] = float("nan")
    try:
        nn.utils.clip_grad_norm_(model.parameters(), max_norm, error_if_nonfinite=True)
        nonfinite = "no error"
    except RuntimeError as err:
        nonfinite = str(err).splitlines()[0][:110]
    return {
        "norms": {
            name: {
                "original": float(o.norm()),
                "clip_grad_norm_": float(n.norm()),
                "clip_grad_value_": float(v.norm()),
            }
            for name, o, n, v in zip(names, original, by_norm, by_value, strict=True)
        },
        "facts": {
            "global norm before (returned by clip_grad_norm_)": round(float(returned), 4),
            "== get_total_norm": bool(torch.isclose(returned, total)),
            "global norm after clip_grad_norm_": round(float(flat(by_norm).norm()), 4),
            "two-stage result == clip_grad_norm_": all(
                torch.allclose(a, b) for a, b in zip(by_norm, two_stage, strict=True)
            ),
            "direction kept by norm clipping (cosine)": round(cosine(original, by_norm), 6),
            "direction kept by value clipping (cosine)": round(cosine(original, by_value), 4),
            "largest |element| after clip_grad_value_": round(float(flat(by_value).abs().max()), 4),
            "norm_type=inf returns the largest |element|": bool(
                torch.isclose(inf_norm, flat(original).abs().max())
            ),
            "error_if_nonfinite=True with a NaN gradient": nonfinite,
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(gradient_clipping())
