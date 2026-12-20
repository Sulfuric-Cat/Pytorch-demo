"""A fresh process, and checking inputs at run time

From torch-tour core/37, AOTInductor. Runs on its own; needs torch.

Generated from src/torch_tour/core/t37_aotinductor.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch._inductor
from torch import nn
from torch.export import Dim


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


# The program run in the fresh process. It imports torch and nothing else: no
# torch_tour, no nn.Module subclass. Everything it needs is in the package.
_CHILD = r"""
import sys
import torch

package, inputs, device = sys.argv[1], sys.argv[2], sys.argv[3]
model = torch._inductor.aoti_load_package(package)
results = {}
for name, x in torch.load(inputs).items():
    try:
        results[name] = model(x.to(device)).cpu()
    except Exception as err:
        results[name] = f"{type(err).__name__}: {str(err).splitlines()[0]}"
results["modules from torch_tour"] = sorted(m for m in sys.modules if m.startswith("torch_tour"))
torch.save(results, inputs + ".out")
"""


def fresh_process(low: int = 1, high: int = 64) -> dict[str, Any]:
    """Load the package in a new Python process, with and without input checks.

    `low` and `high` are the bounds of the dynamic batch dimension.
    """
    device = _device()
    torch.manual_seed(0)
    model = _mlp().to(device)
    x = torch.randn(max(low, 3), 8, device=device)
    program = torch.export.export(
        model, (x,), dynamic_shapes=({0: Dim("batch", min=low, max=high)},)
    )
    generator = torch.Generator().manual_seed(1)
    inputs = {
        f"batch {rows}": torch.randn(rows, 8, generator=generator)
        for rows in sorted({0, 1, max(low, 3), high, high + 1, 2 * high})
    }
    runs = {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        path, _ = _compile(program, Path(folder))
        file = Path(folder) / "inputs.pt"
        torch.save(inputs, file)
        for checks in ("0", "1"):
            # The generated code reads AOTI_RUNTIME_CHECK_INPUTS once per
            # process, so it is set in the child's environment only: this
            # process and its environment stay unchanged.
            env = dict(os.environ, AOTI_RUNTIME_CHECK_INPUTS=checks)
            done = subprocess.run(
                [sys.executable, "-c", _CHILD, path, str(file), str(device)],
                capture_output=True,
                text=True,
                env=env,
                timeout=600,
            )
            if done.returncode != 0:
                runs[checks] = {"child failed": done.stderr.strip().splitlines()[-1:]}
                continue
            runs[checks] = torch.load(str(file) + ".out")
    with torch.no_grad():
        expected = {name: model(t.to(device)).cpu() for name, t in inputs.items()}

    def describe(result: Any, name: str) -> str:
        if isinstance(result, str):
            return result
        return f"ok {tuple(result.shape)}, equals eager: {torch.allclose(result, expected[name])}"

    rows = [
        {
            "input": name,
            "AOTI_RUNTIME_CHECK_INPUTS=0 (default)": describe(runs["0"].get(name), name),
            "AOTI_RUNTIME_CHECK_INPUTS=1": describe(runs["1"].get(name), name),
        }
        for name in inputs
        if "child failed" not in runs["0"] and "child failed" not in runs["1"]
    ]
    return {
        "declared range": f"{low} <= batch <= {high}",
        "runs in the child process": rows or [{"child failed": str(runs["0"]) + str(runs["1"])}],
        "torch_tour modules the child imported": runs["0"].get("modules from torch_tour"),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(fresh_process())
