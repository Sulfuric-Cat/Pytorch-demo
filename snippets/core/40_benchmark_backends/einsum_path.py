"""opt_einsum: the order of contractions

From torch-tour core/40, Benchmarking, threads and backends. Runs on its own; needs torch.

Generated from src/torch_tour/core/t40_benchmark_backends.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.benchmark import Timer


def _us(seconds: float) -> float:
    return round(seconds * 1e6, 3)


def einsum_path(n: int = 400, strategy: str = "auto") -> dict[str, Any]:
    """Let einsum choose the cheapest order for a chain of three operands.

    "ij,jk,kl->il" with a narrow last operand: left to right it multiplies two
    n x n matrices first (n**3 work); right to left never builds anything wider
    than n x 2.
    """
    a, b, c = torch.randn(n, n), torch.randn(n, n), torch.randn(n, 2)
    backend = torch.backends.opt_einsum
    saved = (backend.enabled, backend.strategy)
    out: dict[str, Any] = {"opt_einsum available": backend.is_available()}

    def timed() -> tuple[torch.Tensor, float]:
        result = torch.einsum("ij,jk,kl->il", a, b, c)  # warm-up
        m = Timer("torch.einsum('ij,jk,kl->il', a, b, c)", globals=locals() | {"torch": torch})
        return result, _us(m.blocked_autorange(min_run_time=0.03).median)

    try:
        backend.enabled, backend.strategy = True, strategy
        with_path, out["median us, path search on"] = timed()
        # Disabled, einsum contracts strictly from left to right.
        backend.enabled = False
        left_to_right, out["median us, left to right"] = timed()
    finally:
        backend.enabled, backend.strategy = saved
    out["same result"] = bool(torch.allclose(with_path, left_to_right, rtol=1e-3, atol=1e-3))
    package = backend.get_opt_einsum()
    if package is not None:
        # The package can also explain the plan it would choose.
        path, info = package.contract_path("ij,jk,kl->il", a, b, c, optimize=strategy)
        out["contraction path (pairs of operand positions)"] = str(path)
        out["estimated speedup over left to right"] = round(float(info.speedup), 1)
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(einsum_path())
