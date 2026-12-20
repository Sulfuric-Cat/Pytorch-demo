"""Changing GPU backend flags for a block

From torch-tour core/41, Accelerators and device memory. Runs on its own; needs torch.

Generated from src/torch_tour/core/t41_accelerators.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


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


def gpu_backend_switches() -> dict[str, Any]:
    """Set cuDNN and attention-kernel flags temporarily and restore them.

    The flags can be set on any machine (they are plain settings), which makes it
    possible to show the mechanics here; their effect needs a CUDA device. The
    table of all flags and their meaning is in core/40.
    """
    cudnn, cuda = torch.backends.cudnn, torch.backends.cuda
    before = (cudnn.benchmark, cudnn.deterministic)
    # cudnn.flags sets several flags for a block and restores them on exit:
    # benchmark mode for a fixed-shape training loop, say, without changing the
    # rest of the program.
    with cudnn.flags(enabled=True, benchmark=True, deterministic=False):
        inside = (cudnn.benchmark, cudnn.deterministic)

    # The four implementations of scaled_dot_product_attention each have a
    # switch (beta). Turning one off is how you find out which one misbehaves.
    kernels = {
        "flash": (cuda.flash_sdp_enabled, cuda.enable_flash_sdp),
        "mem_efficient": (cuda.mem_efficient_sdp_enabled, cuda.enable_mem_efficient_sdp),
        "math": (cuda.math_sdp_enabled, cuda.enable_math_sdp),
        "cudnn": (cuda.cudnn_sdp_enabled, cuda.enable_cudnn_sdp),
    }
    toggled = {}
    for name, (is_enabled, enable) in kernels.items():
        saved = is_enabled()
        try:
            enable(False)
            toggled[name] = is_enabled()
        finally:
            enable(saved)

    # Ask in advance whether a fused kernel accepts these inputs. The arguments
    # are query, key, value, mask, dropout, is_causal, enable_gqa.
    q = torch.randn(2, 4, 8, 16, device=pick_device())
    params = cuda.SDPAParams(q, q, q, None, 0.0, False, False)
    return {
        "cudnn (benchmark, deterministic) before": before,
        "inside cudnn.flags(benchmark=True)": inside,
        "after the block": (cudnn.benchmark, cudnn.deterministic),
        "sdp kernels enabled after enable_*(False)": toggled,
        "sdp kernels enabled after restoring": {k: v[0]() for k, v in kernels.items()},
        "is_flash_attention_available()": cuda.is_flash_attention_available(),
        "can_use_flash_attention(params)": cuda.can_use_flash_attention(params),
        "can_use_efficient_attention(params)": cuda.can_use_efficient_attention(params),
        "can_use_cudnn_attention(params)": cuda.can_use_cudnn_attention(params),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(gpu_backend_switches())
