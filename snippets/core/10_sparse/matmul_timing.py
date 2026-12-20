"""Sparse against dense matrix multiplication: timing

From torch-tour core/10, Sparse tensors. Runs on its own; needs torch.

Generated from src/torch_tour/core/t10_sparse.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import time
import warnings
from collections.abc import Iterator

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


@contextlib.contextmanager
def _quiet() -> Iterator[None]:
    """Mute the one-time "Sparse CSR tensor support is in beta state" notice.

    PyTorch emits it once per process when the first compressed tensor is
    created; whichever demo ran first would otherwise print it.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
        yield


def matmul_timing(n: int = 1500, columns: int = 32, repeats: int = 5, seed: int = 0) -> dict:
    """Time `A @ X` for an `n` x `n` matrix A stored dense, as COO and as CSR.

    Dense kernels are heavily vectorized, so sparse only wins when A is very
    sparse; where the crossover lies depends on the machine. The numbers are a
    measurement on this machine at this moment, nothing more.
    """
    device = pick_device()
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, columns, generator=g).to(device)
    densities = [0.001, 0.01, 0.05, 0.2]
    times: dict[str, list[float]] = {"dense": [], "COO": [], "CSR": []}

    def best_of(matrix: torch.Tensor) -> float:
        matrix @ x  # warm-up: the first call pays for lazy initialization
        best = float("inf")
        for _ in range(repeats):
            start = time.perf_counter()
            matrix @ x
            if device.type != "cpu":
                # Accelerators return before the work is done.
                torch.accelerator.synchronize()
            best = min(best, time.perf_counter() - start)
        # The minimum is the least disturbed run on a shared machine.
        return best * 1e3

    with _quiet():
        for density in densities:
            mask = torch.rand(n, n, generator=g) < density
            a = (torch.randn(n, n, generator=g) * mask).to(device)
            times["dense"].append(best_of(a))
            times["COO"].append(best_of(a.to_sparse()))
            try:
                times["CSR"].append(best_of(a.to_sparse_csr()))
            except (NotImplementedError, RuntimeError):
                # Not every accelerator backend implements CSR.
                times["CSR"].append(float("nan"))
    return {"density": densities, "milliseconds": times, "device": str(device), "n": n}


if __name__ == "__main__":
    from pprint import pprint

    pprint(matmul_timing())
