"""torch.cuda: NVTX ranges, Jiterator and TunableOp

From torch-tour core/41, Accelerators and device memory. Runs on its own; needs torch.

Generated from src/torch_tour/core/t41_accelerators.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def cuda_tools() -> dict[str, Any]:
    """Three smaller CUDA tools: profiler annotations, runtime-compiled kernels, tuned GEMMs."""
    nvtx = torch.cuda.nvtx
    x = torch.rand(8, device="cuda")
    # NVTX ranges show up as named spans in NVIDIA's profilers (Nsight Systems,
    # nvprof). Without one attached they cost almost nothing.
    nvtx.mark("demo start")
    nvtx.range_push("manual range")
    y = x * 2
    nvtx.range_pop()
    with nvtx.range("range for step {}", 1):
        y = y + 1

    # Jiterator (beta) compiles an elementwise CUDA kernel from a C++ snippet at
    # first use; broadcasting and type promotion come for free.
    code = "template <typename T> T scaled_sum(T a, T b, T alpha) { return a + alpha * b; }"
    scaled_sum = torch.cuda.jiterator._create_jit_fn(code, alpha=1.0)
    jit = scaled_sum(x, y, alpha=0.5)

    tunable = torch.cuda.tunable
    return {
        "nvtx": "one mark and two ranges were emitted",
        "jiterator matches a + 0.5 * b": bool(torch.allclose(jit, x + 0.5 * y)),
        # TunableOp picks the fastest GEMM implementation per shape and stores
        # the choice in a CSV file. It is used on ROCm (AMD) builds; elsewhere
        # the switches exist and stay off.
        "tunable.is_enabled()": tunable.is_enabled(),
        "tunable.tuning_is_enabled()": tunable.tuning_is_enabled(),
        "tunable.get_filename()": tunable.get_filename(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(cuda_tools())
