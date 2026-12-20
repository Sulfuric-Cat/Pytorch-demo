"""float32 versus autocast: accuracy, memory, speed

From torch-tour core/30, Automatic mixed precision. Runs on its own; needs torch.

Generated from src/torch_tour/core/t30_amp.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import time
from typing import Any

import torch
from torch import nn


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


def _low_dtype(device: torch.device, dtype: str) -> torch.dtype:
    """The autocast dtype: the device's default, or the one asked for by name."""
    if dtype == "default":
        # float16 for CUDA, XPU and MPS, bfloat16 for CPU.
        return torch.get_autocast_dtype(device.type)
    return {"bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def float32_vs_autocast(
    dtype: str = "bfloat16", batch: int = 64, width: int = 512, repeats: int = 3
) -> dict[str, Any]:
    """The same forward pass in float32 and under autocast.

    The outputs agree to about two or three significant digits (bfloat16 keeps
    8 bits of mantissa). Activation memory is computed from the dtypes the
    hooks saw, so it is exact; the times are measured once and only reported,
    because they depend on the CPU (bfloat16 matmuls gain most on CPUs with
    AVX512-BF16 or AMX instructions) and on what else the machine is doing.
    """
    device = pick_device()
    low = _low_dtype(device, dtype)
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(width, width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 10)
    ).to(device)
    x = torch.randn(batch, width, generator=torch.Generator().manual_seed(1)).to(device)
    # Bytes of every layer's output, collected by forward hooks: computed from
    # numel and element_size, so the comparison is exact, unlike a timing.
    sizes: dict[str, list[int]] = {"float32": [], "autocast": []}

    def run(enabled: bool) -> tuple[torch.Tensor, float]:
        key = "autocast" if enabled else "float32"
        handles = [
            m.register_forward_hook(
                lambda _m, _i, o, key=key: sizes[key].append(o.numel() * o.element_size())
            )
            for m in model
        ]
        with torch.no_grad(), torch.autocast(device.type, dtype=low, enabled=enabled):
            out = model(x)
            for handle in handles:
                handle.remove()
            # The first call above also served as a warm-up (one-time setup,
            # weight conversion); only the repeats are timed.
            start = time.perf_counter()
            for _ in range(repeats):
                model(x)
            # Accelerators run asynchronously: wait, or the clock stops early.
            if device.type != "cpu":
                torch.accelerator.synchronize()
        return out.float(), (time.perf_counter() - start) / repeats

    reference, t32 = run(False)
    mixed, tlow = run(True)
    return {
        "device": str(device),
        "autocast dtype": _name(low),
        "max |difference| of outputs": float((reference - mixed).abs().max()),
        "max |output|": float(reference.abs().max()),
        "outputs close (rtol 5e-2, atol 5e-2)": bool(
            torch.allclose(reference, mixed, rtol=5e-2, atol=5e-2)
        ),
        "activation bytes, float32": sum(sizes["float32"]),
        "activation bytes, autocast": sum(sizes["autocast"]),
        "activation bytes per layer, autocast / float32": [
            a / b for a, b in zip(sizes["autocast"], sizes["float32"], strict=True)
        ],
        "seconds per forward, float32 (reported only)": t32,
        "seconds per forward, autocast (reported only)": tlow,
        "CPU capability": torch.backends.cpu.get_cpu_capability(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(float32_vs_autocast())
