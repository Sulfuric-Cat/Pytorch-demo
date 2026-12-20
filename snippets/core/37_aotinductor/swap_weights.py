"""inductor_configs: which weights can be swapped later

From torch-tour core/37, AOTInductor. Runs on its own; needs torch.

Generated from src/torch_tour/core/t37_aotinductor.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch._inductor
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


def _mlp(hidden: int = 16) -> nn.Module:
    return nn.Sequential(nn.Linear(8, hidden), nn.ReLU(), nn.Linear(hidden, 4)).eval()


def _device() -> torch.device:
    # The AOTInductor guide covers CPU, CUDA and Intel GPU (XPU). Other
    # accelerators fall back to the CPU rather than fail half-way through.
    device = pick_device()
    return device if device.type in ("cpu", "cuda", "xpu") else torch.device("cpu")


def _compile(
    program: torch.export.ExportedProgram, folder: Path, configs: dict[str, Any] | None = None
) -> tuple[str, float]:
    """Compile and package into `folder`; returns the package path and the seconds taken."""
    start = time.perf_counter()
    try:
        # package_path must be a str: in 2.15 a pathlib.Path compiles fine but
        # then fails an internal check ("expected res == package_path").
        path = torch._inductor.aoti_compile_and_package(
            program, package_path=str(folder / "model.pt2"), inductor_configs=configs
        )
    finally:
        # Compilation leaves dynamo and inductor state behind in this process.
        torch.compiler.reset()
    return path, time.perf_counter() - start


def swap_weights(keep_constants: bool = True) -> dict[str, Any]:
    """Compile once, then load the weights of a second model into the compiled package.

    `keep_constants` sets the inductor option always_keep_tensor_constants.
    """
    device = _device()
    torch.manual_seed(0)
    model, retrained = _mlp().to(device), _mlp().to(device)
    x = torch.randn(3, 8, device=device)
    program = torch.export.export(model, (x,))
    # inductor_configs takes the same options as torch._inductor.config.
    # By default inductor writes tiny tensors (here the 4 numbers of the last
    # bias) into the generated code as literals. They are then no longer
    # weights, and nothing can replace them after compilation.
    configs = {"always_keep_tensor_constants": keep_constants}
    passed = dict(configs)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        path, _ = _compile(program, Path(folder), configs)
        compiled = torch._inductor.aoti_load_package(path)
        names = compiled.get_constant_fqns()
        state = retrained.state_dict()
        try:
            # check_full_update=True insists that every weight gets a value.
            compiled.load_constants(state, check_full_update=True)
            outcome = "loaded"
        except RuntimeError as err:
            outcome = f"RuntimeError: {str(err).splitlines()[0]}"
        with torch.no_grad():
            out = compiled(x)
            result = {
                "equals the original model": torch.allclose(out, model(x), atol=1e-5),
                "equals the retrained model": torch.allclose(out, retrained(x), atol=1e-5),
            }
        del compiled
    return {
        "inductor_configs passed": passed,
        # aoti_compile_and_package adds its own entries to the caller's dict.
        "the same dict after the call": configs,
        "get_constant_fqns()": sorted(names),
        "state_dict keys": sorted(state),
        "load_constants(retrained.state_dict())": outcome,
        "afterwards the package output": result,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(swap_weights())
