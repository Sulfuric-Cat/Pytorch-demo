"""The code inductor generates

From torch-tour core/32, torch.compile. Runs on its own; needs torch.

Generated from src/torch_tour/core/t32_compile.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
from typing import Any

import torch
import torch._dynamo
import torch._inductor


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


# Every torch log line starts with a level letter, a timestamp, the process id and
# the emitting file. Stripping that prefix leaves the part worth reading.
_LOG_PREFIX = re.compile(r"^[VIWE]\d{4} [\d:.]+ \d+ \S+\] (\[\d+/\d+(_\d+)?\] )?(\[\w+\] ?)?")


def _clean_log(text: str, limit: int = 60) -> str:
    lines = [_LOG_PREFIX.sub("", line) for line in text.splitlines()]
    if len(lines) > limit:
        lines = [*lines[:limit], f"... ({len(lines) - limit} more lines)"]
    return "\n".join(lines)


def generated_code(n: int = 8) -> dict[str, Any]:
    """Capture the output_code artifact: the wrapper and the fused C++ (or Triton) kernel."""
    if os.environ.get("TORCH_LOGS"):
        raise Unavailable(
            "TORCH_LOGS is set in the environment, which overrides torch._logging.set_logs.",
            "Unset TORCH_LOGS to run this demo.",
        )

    def f(x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x) * 2 + 1

    captured = io.StringIO()
    try:
        with contextlib.redirect_stderr(captured):
            torch._logging.set_logs(output_code=True)
            torch.compile(f)(torch.ones(n, device=pick_device()))
    finally:
        torch._logging.set_logs()
        torch.compiler.reset()
    lines = _clean_log(captured.getvalue(), limit=10_000).splitlines()
    # The three pointwise operations become one loop: find the kernel by its name.
    start = next((i for i, line in enumerate(lines) if "fused" in line), 0)
    return {
        "total lines of generated code": len(lines),
        "kernel names": sorted({m for line in lines for m in re.findall(r"\w*fused\w+", line)}),
        "kernel source": "\n".join(lines[start : start + 45]),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(generated_code())
