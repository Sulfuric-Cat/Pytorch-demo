"""GPU backend flags, read on any machine

From torch-tour core/40, Benchmarking, threads and backends. Runs on its own; needs torch.

Generated from src/torch_tour/core/t40_benchmark_backends.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def gpu_backend_flags() -> list[dict[str, Any]]:
    """The switches of the GPU backends and what each one trades.

    Reading a flag needs no GPU, so this table works everywhere; the values only
    take effect where the backend exists. core/41 changes some of them.
    """
    b = torch.backends
    # Read-only on purpose: these are process-wide settings, and the two that
    # matter most for speed (cudnn.benchmark and TF32) also change results.
    return [
        {"flag": "cuda.is_built()", "value": b.cuda.is_built(), "meaning": "compiled with CUDA"},
        {
            "flag": "cuda.matmul.allow_tf32",
            "value": b.cuda.matmul.allow_tf32,
            "meaning": "TensorFloat-32 in matmul: faster on Ampere and newer, ~3 fewer digits",
        },
        {
            "flag": "cuda.matmul.fp32_precision",
            "value": b.cuda.matmul.fp32_precision,
            "meaning": "the newer spelling of the same choice: ieee, tf32 or none (inherit)",
        },
        {
            "flag": "cudnn.is_available() / version()",
            "value": f"{b.cudnn.is_available()} / {b.cudnn.version()}",
            "meaning": "cuDNN provides GPU convolution and RNN kernels",
        },
        {"flag": "cudnn.enabled", "value": b.cudnn.enabled, "meaning": "use cuDNN at all"},
        {
            "flag": "cudnn.benchmark",
            "value": b.cudnn.benchmark,
            "meaning": "time several convolution algorithms per new input shape, keep the fastest",
        },
        {
            "flag": "cudnn.deterministic",
            "value": b.cudnn.deterministic,
            "meaning": "only deterministic convolution algorithms (reproducible, can be slower)",
        },
        {
            "flag": "cudnn.allow_tf32",
            "value": b.cudnn.allow_tf32,
            "meaning": "TensorFloat-32 in cuDNN convolutions",
        },
        {
            "flag": "cusparselt.is_available() / version() / get_max_alg_id()",
            "value": (
                f"{b.cusparselt.is_available()} / {b.cusparselt.version()} / "
                f"{b.cusparselt.get_max_alg_id()}"
            ),
            "meaning": "cuSPARSELt accelerates semi-structured (2:4) sparse matmul",
        },
        {
            "flag": "miopen.immediate",
            "value": b.miopen.immediate,
            "meaning": "AMD ROCm: skip MIOpen's algorithm search (faster start, slower steady state)",
        },
        {
            "flag": "mps.is_built() / is_available()",
            "value": f"{b.mps.is_built()} / {b.mps.is_available()}",
            "meaning": "Apple Metal backend compiled in / usable on this machine",
        },
    ]


if __name__ == "__main__":
    from pprint import pprint

    pprint(gpu_backend_flags())
