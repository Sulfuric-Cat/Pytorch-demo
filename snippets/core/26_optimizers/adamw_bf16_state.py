"""AdamW with BF16 optimizer state

From torch-tour core/26, Optimizers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t26_optimizers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.optim import functional as optim_functional


class Unavailable(RuntimeError):
    """A feature cannot run on this machine. `reason` says why, `fix` how to enable it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(reason if not fix else f"{reason} {fix}")
        self.reason = reason
        self.fix = fix


def pick_device(prefer: str | None = None) -> torch.device:
    """Best device for a demo.

    `torch.accelerator` is the device-agnostic API: it reports whichever of
    cuda / mps / xpu / mtia this build and machine support, so the same code
    runs everywhere without an if-chain over backends.
    """
    if prefer and prefer != "auto":
        device = torch.device(prefer)
        if device.type != "cpu" and not _device_usable(device.type):
            raise Unavailable(
                f"Device {prefer!r} is not available on this machine.",
                "Choose 'auto' or 'cpu'.",
            )
        return device
    if torch.accelerator.is_available():
        return torch.accelerator.current_accelerator()  # type: ignore[return-value]
    return torch.device("cpu")


def _device_usable(kind: str) -> bool:
    if kind == "cuda":
        return torch.cuda.is_available()
    if kind == "mps":
        return torch.backends.mps.is_available()
    if kind == "xpu":
        return hasattr(torch, "xpu") and torch.xpu.is_available()
    acc = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else None
    return acc is not None and acc.type == kind


def adamw_bf16_state() -> dict[str, Any]:
    """Keep AdamW's two moment buffers in bfloat16 while the weights stay float32.

    The moments are two extra copies of the model; halving them saves a third
    of the memory that weights plus optimizer state take. Only the fused CUDA
    kernel supports this mix of dtypes, so on other devices this demo does the
    float32 version of the same functional step and reports what the mixed call
    answers.
    """
    device = pick_device()
    torch.manual_seed(0)
    model = nn.Linear(16, 4, device=device)
    params = list(model.parameters())
    on_cuda = device.type == "cuda"
    # The documented combination: FP32 parameters and gradients, BF16 moments,
    # FP32 step counters on the same device, fused=True.
    moment_dtype = torch.bfloat16 if on_cuda else torch.float32

    def new_state(dtype: torch.dtype) -> list[dict[str, torch.Tensor]]:
        return [
            {
                "step": torch.zeros((), device=p.device, dtype=torch.float32),
                "exp_avg": torch.zeros_like(p, dtype=dtype),
                "exp_avg_sq": torch.zeros_like(p, dtype=dtype),
            }
            for p in params
        ]

    @torch.no_grad()
    def adamw_step(state: list[dict[str, torch.Tensor]], fused: bool | None) -> None:
        # Parameters without a gradient must be dropped from every list alike,
        # because the lists are matched by position.
        active = [(p, s) for p, s in zip(params, state, strict=True) if p.grad is not None]
        optim_functional.adamw(
            params=[p for p, _ in active],
            grads=[p.grad for p, _ in active],
            exp_avgs=[s["exp_avg"] for _, s in active],
            exp_avg_sqs=[s["exp_avg_sq"] for _, s in active],
            max_exp_avg_sqs=[],
            state_steps=[s["step"] for _, s in active],
            fused=fused,
            amsgrad=False,
            beta1=0.9,
            beta2=0.999,
            lr=1e-3,
            weight_decay=1e-2,
            eps=1e-8,
            maximize=False,
        )

    state = new_state(moment_dtype)
    before = model.weight.detach().clone()
    model(torch.randn(8, 16, device=device)).square().mean().backward()
    adamw_step(state, fused=True if on_cuda else None)

    mixed = "ran (fused CUDA kernel)"
    if not on_cuda:
        try:
            adamw_step(new_state(torch.bfloat16), fused=True)
            mixed = f"ran on {device.type}"
        except RuntimeError as err:
            mixed = f"refused on {device.type}: {err}"

    weights = sum(p.numel() * p.element_size() for p in params)
    return {
        "device": str(device),
        "moment dtype used": str(moment_dtype).removeprefix("torch."),
        "weights moved": bool((model.weight.detach() - before).abs().max() > 0),
        "step counter": float(state[0]["step"]),
        "BF16 moments with FP32 weights": mixed,
        "bytes: weights (float32)": weights,
        "bytes: two float32 moment buffers": 2 * weights,
        "bytes: two bfloat16 moment buffers": weights,
        "weights + state, relative to all-float32": (weights + weights) / (3 * weights),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(adamw_bf16_state())
