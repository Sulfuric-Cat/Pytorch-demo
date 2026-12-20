"""torch.cpu.get_capabilities: the instruction sets of this CPU

From torch-tour core/41, Accelerators and device memory. Runs on its own; needs torch.

Generated from src/torch_tour/core/t41_accelerators.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch

_CPU_FAMILIES = {
    "SSE": ("sse", "sse2", "sse3", "ssse3", "sse4_1", "sse4_2", "sse4a"),
    "AVX": ("avx", "avx2", "avx_vnni", "f16c", "fma3", "fma4"),
    "AVX-512": (
        "avx512_f",
        "avx512_cd",
        "avx512_dq",
        "avx512_bw",
        "avx512_vl",
        "avx512_vnni",
        "avx512_bf16",
        "avx512_fp16",
    ),
    "AVX10 / AMX": ("avx10_1", "avx10_2", "amx_tile", "amx_int8", "amx_bf16", "amx_fp16"),
    "Arm": ("neon", "fp16_arith", "bf16", "i8mm", "dot", "sve", "sve2", "sme", "sme2"),
}


def cpu_capabilities() -> dict[str, Any]:
    """What the CPU supports, detected at runtime.

    torch picks vectorized kernels by these flags. They explain why the same
    wheel is faster on one machine than another, and whether bfloat16 or float16
    autocast on CPU has hardware support (avx512_bf16, amx_bf16, avx512_fp16).
    """
    caps = torch.cpu.get_capabilities()
    families = {}
    for family, names in _CPU_FAMILIES.items():
        # A key that is absent is a feature of the other architecture.
        present = {name: bool(caps[name]) for name in names if name in caps}
        if present:
            families[family] = present
    return {
        "architecture": caps["architecture"],
        "capabilities reported": len(caps),
        "supported": sum(1 for v in caps.values() if v is True),
        "families": families,
        # The mapping is read-only: capabilities describe hardware, they cannot be set.
        "type": type(caps).__name__,
        "kernels dispatched for": torch.backends.cpu.get_cpu_capability(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(cpu_capabilities())
