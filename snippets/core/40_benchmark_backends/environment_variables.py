"""Environment variables that change torch

From torch-tour core/40, Benchmarking, threads and backends. Runs on its own; needs only the standard library.

Generated from src/torch_tour/core/t40_benchmark_backends.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import os
from typing import Any

# name, group, what it does. A selection of the variables on the docs pages.
_ENVIRONMENT = (
    ("OMP_NUM_THREADS", "threading", "default number of OpenMP (intra-op) threads"),
    ("MKL_NUM_THREADS", "threading", "threads for oneMKL; wins over OMP_NUM_THREADS"),
    ("CUDA_VISIBLE_DEVICES", "cuda", "which GPUs the process can see, and their order"),
    ("CUDA_LAUNCH_BLOCKING", "cuda", "1 makes CUDA calls synchronous: exact error locations"),
    ("PYTORCH_ALLOC_CONF", "cuda", "allocator options, e.g. max_split_size_mb"),
    ("PYTORCH_CUDA_ALLOC_CONF", "cuda", "older alias of PYTORCH_ALLOC_CONF"),
    ("PYTORCH_NO_CUDA_MEMORY_CACHING", "cuda", "1 disables the caching allocator (debugging)"),
    ("PYTORCH_NVML_BASED_CUDA_CHECK", "cuda", "1 checks for CUDA through NVML: fork-safe"),
    ("CUBLAS_WORKSPACE_CONFIG", "cuda", "cuBLAS workspace; needed for deterministic matmul"),
    ("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "cuda", "1 forces TF32 on, whatever the code sets"),
    ("NVIDIA_TF32_OVERRIDE", "cuda", "0 disables TF32 in every NVIDIA library"),
    ("PYTORCH_ENABLE_MPS_FALLBACK", "mps", "1 runs operators MPS lacks on the CPU"),
    ("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "mps", "hard limit of MPS allocations (default 1.7)"),
    ("PYTORCH_MPS_FAST_MATH", "mps", "1 enables fast math in MPS Metal kernels"),
    ("TORCH_LOGS", "debugging", "which components and artifacts log (see core/49)"),
    ("TORCH_SHOW_CPP_STACKTRACES", "debugging", "1 adds the C++ stack to error messages"),
    ("TORCH_CPP_LOG_LEVEL", "debugging", "verbosity of the C++ logger: INFO .. FATAL"),
    ("TORCH_DIST_NAN_CHECK", "debugging", "1 scans torch.distributed send buffers for NaN"),
    ("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "misc", "1 forces torch.load(weights_only=True)"),
    ("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "misc", "1 makes weights_only=False the default"),
    ("TORCH_AUTOGRAD_SHUTDOWN_WAIT_LIMIT", "misc", "seconds to wait for autograd threads at exit"),
    ("TORCH_DEVICE_BACKEND_AUTOLOAD", "misc", "1 imports out-of-tree device backends at start"),
    ("TORCH_HOME", "misc", "where torch.hub caches downloads (see core/48)"),
)


def environment_variables(group: str = "all") -> list[dict[str, Any]]:
    """The variables worth knowing, and whether each is set in this process.

    Most are read once when torch (or the library behind it) starts, so they
    must be set before the process launches, not from Python afterwards.
    """
    rows = []
    for name, kind, meaning in _ENVIRONMENT:
        if group not in ("all", kind):
            continue
        # Only reads the environment; nothing is changed.
        value = os.environ.get(name)
        rows.append(
            {
                "variable": name,
                "group": kind,
                "set here": value is not None,
                "value": value if value is not None else "",
                "what it does": meaning,
            }
        )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(environment_variables())
