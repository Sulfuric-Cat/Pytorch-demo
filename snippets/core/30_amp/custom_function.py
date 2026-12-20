"""custom_fwd and custom_bwd on a custom autograd Function

From torch-tour core/30, Automatic mixed precision. Runs on its own; needs torch.

Generated from src/torch_tour/core/t30_amp.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


class _ScaledMatmul(torch.autograd.Function):
    """x @ w, written as a custom Function, that records the autocast state it sees."""

    seen: ClassVar[dict[str, Any]] = {}

    @staticmethod
    @torch.amp.custom_fwd(device_type="cpu", cast_inputs=torch.float32)
    def forward(ctx, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, w)
        _ScaledMatmul.seen["forward: input dtypes"] = (_name(x.dtype), _name(w.dtype))
        _ScaledMatmul.seen["forward: autocast enabled"] = torch.is_autocast_enabled("cpu")
        return x @ w

    @staticmethod
    @torch.amp.custom_bwd(device_type="cpu")
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, w = ctx.saved_tensors
        _ScaledMatmul.seen["backward: autocast enabled"] = torch.is_autocast_enabled("cpu")
        return grad @ w.T, x.T @ grad


class _FollowMatmul(torch.autograd.Function):
    """The same Function without cast_inputs: it follows the surrounding autocast state."""

    seen: ClassVar[dict[str, Any]] = {}

    @staticmethod
    @torch.amp.custom_fwd(device_type="cpu")
    def forward(ctx, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, w)
        _FollowMatmul.seen["forward: input dtypes"] = (_name(x.dtype), _name(w.dtype))
        _FollowMatmul.seen["forward: autocast enabled"] = torch.is_autocast_enabled("cpu")
        return x @ w

    @staticmethod
    @torch.amp.custom_bwd(device_type="cpu")
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, w = ctx.saved_tensors
        _FollowMatmul.seen["backward: autocast enabled"] = torch.is_autocast_enabled("cpu")
        # Under autocast this matmul runs in bfloat16 again; the gradients are
        # cast back to each input's dtype by autograd.
        return grad @ w.T, x.T @ grad


def custom_function() -> dict[str, Any]:
    """Make a custom Function behave predictably inside autocast regions.

    A Function's forward and backward are plain Python, and backward runs
    later, outside the region. `custom_fwd(cast_inputs=torch.float32)` casts
    floating-point inputs and runs forward with autocast off (for code that
    must run in float32); without `cast_inputs` forward sees the region's
    state. `custom_bwd` makes backward run with the state forward ran with.
    """
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4, 4, generator=g).bfloat16().requires_grad_()
    w = torch.randn(4, 4, generator=g).requires_grad_()
    out: dict[str, Any] = {}
    for label, fn in (("cast_inputs=float32", _ScaledMatmul), ("no cast_inputs", _FollowMatmul)):
        fn.seen.clear()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            y = fn.apply(x, w)
        y.float().sum().backward()
        out[label] = {**fn.seen, "output dtype": _name(y.dtype)}
    # Outside a region custom_fwd does nothing: bfloat16 inputs are not cast
    # to float32, and the output stays bfloat16.
    outside = _ScaledMatmul.apply(x.detach(), w.detach().bfloat16())
    out["outside a region, cast_inputs=float32: output dtype"] = _name(outside.dtype)
    out["gradient dtypes follow the inputs"] = (_name(x.grad.dtype), _name(w.grad.dtype))
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(custom_function())
