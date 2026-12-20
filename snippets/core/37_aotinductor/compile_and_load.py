"""Compile, package and load

From torch-tour core/37, AOTInductor. Runs on its own; needs torch.

Generated from src/torch_tour/core/t37_aotinductor.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import torch
import torch._inductor
from torch import nn
from torch.export import Dim
from torch.export.pt2_archive import is_pt2_package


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


def _entries(path: str) -> list[dict[str, Any]]:
    """The files inside a .pt2 package, with what each one is for."""
    kinds = {
        ".so": "compiled model (shared library)",
        ".dll": "compiled model (shared library)",
        ".cpp": "generated C++ source, kept for reading",
        ".json": "metadata",
        ".blob": "weights",
    }
    rows = []
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            name = info.filename
            kind = next((v for k, v in kinds.items() if name.endswith(k)), "archive bookkeeping")
            if "/weights/" in name:
                kind = "weights"
            # Generated files are named by a content hash; shorten it for display.
            short = "/".join(
                part if len(part) < 40 else part[:8] + "…" + part[part.index(".") :]
                for part in name.split("/")
            )
            rows.append({"entry": short, "bytes": info.file_size, "what": kind})
    return rows


def compile_and_load(hidden: int = 16, batch: int = 3) -> dict[str, Any]:
    """Export an MLP with a dynamic batch, compile it to a .pt2 and run the package."""
    device = _device()
    torch.manual_seed(0)
    model = _mlp(hidden).to(device)
    x = torch.randn(batch, 8, device=device)
    # Sizes are baked in unless declared dynamic, exactly as for torch.export.
    program = torch.export.export(model, (x,), dynamic_shapes=({0: Dim("batch", min=1, max=64)},))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        path, seconds = _compile(program, Path(folder))
        size = Path(path).stat().st_size
        entries = _entries(path)
        start = time.perf_counter()
        compiled = torch._inductor.aoti_load_package(path)
        load_ms = (time.perf_counter() - start) * 1000
        # A package can also be loaded from its unzipped folder.
        unpacked = Path(folder) / "unpacked"
        with zipfile.ZipFile(path) as archive:
            archive.extractall(unpacked)
        from_folder = torch._inductor.aoti_load_package(str(unpacked))
        with torch.no_grad():
            batches = {}
            for rows in (batch, 1, 17, 64):
                xb = torch.randn(rows, 8, device=device)
                batches[f"batch {rows}"] = torch.allclose(compiled(xb), model(xb), atol=1e-5)
            same_folder = torch.allclose(from_folder(x), compiled(x))
        # On Windows, torch 2.15's is_pt2_package returns False even for a
        # valid package: it splits zip entry names on os.path.sep, a backslash
        # there, while zip names always use "/".
        recognised = is_pt2_package(path)
        metadata = compiled.get_metadata()
        constants = compiled.get_constant_fqns()
        del compiled, from_folder  # release the shared libraries before the folder goes
    return {
        "device": str(device),
        "aoti_compile_and_package returned": f"{type(path).__name__} ending in {Path(path).name!r}",
        "compile seconds": round(seconds, 2),
        "load milliseconds": round(load_ms, 2),
        "package bytes": size,
        "is_pt2_package": recognised,
        "package entries": entries,
        "output equals eager, per batch size": batches,
        "loaded from the unzipped folder: same output": same_folder,
        "get_metadata()": metadata,
        # Weights the runtime can replace (see the weights demo). Tensors with
        # only a few elements may be missing: inductor inlines them into the code.
        "get_constant_fqns()": constants,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(compile_and_load())
