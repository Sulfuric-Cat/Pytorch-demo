"""float32 matmul precision and denormal numbers

From torch-tour core/40, Benchmarking, threads and backends. Runs on its own; needs torch.

Generated from src/torch_tour/core/t40_benchmark_backends.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def precision_switches() -> dict[str, Any]:
    """Two global switches that trade exactness for speed."""
    matmul = torch.backends.cuda.matmul
    saved = (torch.get_float32_matmul_precision(), matmul.fp32_precision)
    out: dict[str, Any] = {"get_float32_matmul_precision()": saved[0]}
    try:
        for level in ("high", "medium"):
            # "high" and "medium" allow TF32 or bfloat16 arithmetic inside
            # float32 matrix products where a backend has such kernels (CUDA
            # tensor cores). On CPU the setting is accepted and changes nothing.
            torch.set_float32_matmul_precision(level)
            out[f"after set_float32_matmul_precision('{level}')"] = (
                f"cuda.matmul.allow_tf32={matmul.allow_tf32}, "
                f"fp32_precision={matmul.fp32_precision}"
            )
    finally:
        torch.set_float32_matmul_precision(saved[0])
        # Setting the level also writes the backend flag; put that back as well.
        matmul.fp32_precision = saved[1]
    out["restored"] = f"{torch.get_float32_matmul_precision()}, fp32_precision={saved[1]}"

    # Denormals are the tiny numbers below the smallest normal float. CPUs
    # handle them in slow microcode, so code that decays towards zero (filters,
    # recurrent states) can become many times slower. Flushing treats them as 0.
    tiny = torch.tensor([1e-40])  # below float32's smallest normal number, 1.18e-38
    out["1e-40 * 1.0 by default"] = (tiny * 1.0).item()
    supported = torch.set_flush_denormal(True)
    try:
        out["set_flush_denormal(True) supported"] = supported
        out["1e-40 * 1.0 with flushing"] = (tiny * 1.0).item()
    finally:
        torch.set_flush_denormal(False)
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(precision_switches())
