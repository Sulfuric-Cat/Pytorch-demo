"""CPU backends on this machine

From torch-tour core/40, Benchmarking, threads and backends. Runs on its own; needs torch.

Generated from src/torch_tour/core/t40_benchmark_backends.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def cpu_backends() -> list[dict[str, Any]]:
    """One row per torch.backends module that matters on CPU: is it there, and what for."""
    b = torch.backends
    dsls = b.python_native.available_dsls
    # Every value is a query; nothing is switched here. What "available" means
    # differs per backend: compiled into this build (mkl, mkldnn, openmp, nnpack,
    # kleidiai) or importable at runtime (opt_einsum, the python_native DSLs).
    return [
        {
            "backend": "cpu.get_cpu_capability()",
            "value": b.cpu.get_cpu_capability(),
            "meaning": "widest vector instruction set the kernels were dispatched to",
        },
        {
            "backend": "mkl.is_available()",
            "value": b.mkl.is_available(),
            "meaning": "Intel oneMKL provides BLAS/LAPACK (matmul, linalg) and FFT",
        },
        {
            "backend": "mkldnn.is_available()",
            "value": b.mkldnn.is_available(),
            "meaning": "oneDNN provides CPU convolution, pooling and bf16 kernels",
        },
        {
            "backend": "mkldnn.enabled",
            "value": b.mkldnn.enabled,
            "meaning": "switch; off falls back to the slower built-in kernels",
        },
        {
            "backend": "openmp.is_available()",
            "value": b.openmp.is_available(),
            "meaning": "OpenMP runs the intra-op thread pool",
        },
        {
            "backend": "opt_einsum.is_available()",
            "value": b.opt_einsum.is_available(),
            "meaning": "the opt_einsum package is installed: einsum can reorder contractions",
        },
        {
            "backend": "opt_einsum.enabled / strategy",
            "value": f"{b.opt_einsum.enabled} / {b.opt_einsum.strategy}",
            "meaning": "use it, and how hard to search (auto, greedy, optimal)",
        },
        {
            "backend": "nnpack.is_available()",
            "value": b.nnpack.is_available(),
            "meaning": "NNPACK convolution kernels, a fallback when oneDNN is absent",
        },
        {
            "backend": "mha.get_fastpath_enabled()",
            "value": b.mha.get_fastpath_enabled(),
            "meaning": "inference fast path of MultiheadAttention / TransformerEncoder",
        },
        {
            "backend": "kleidiai.is_available()",
            "value": b.kleidiai.is_available(),
            "meaning": "Arm KleidiAI kernels (Arm CPUs with SME/SVE only)",
        },
        {
            "backend": "python_native.available_dsls",
            "value": ", ".join(dsls) or "(none)",
            "meaning": "kernel DSLs (Triton, ...) whose native operators can run here",
        },
    ]


if __name__ == "__main__":
    from pprint import pprint

    pprint(cpu_backends())
