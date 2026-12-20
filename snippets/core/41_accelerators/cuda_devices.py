"""torch.cuda: devices and their properties

From torch-tour core/41, Accelerators and device memory. Runs on its own; needs torch.

Generated from src/torch_tour/core/t41_accelerators.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def _mb(n_bytes: int) -> float:
    return round(n_bytes / 2**20, 3)


def cuda_devices() -> list[dict[str, Any]]:
    """One row per visible GPU: name, compute capability, memory and feature support."""
    rows = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        major, minor = torch.cuda.get_device_capability(index)
        free, total = torch.cuda.mem_get_info(index)
        # torch.cuda.device is the CUDA-only context manager that
        # torch.accelerator.device_index generalizes.
        with torch.cuda.device(index):
            current = torch.cuda.current_device()
        rows.append(
            {
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "compute capability": f"{major}.{minor}",
                "total memory MiB": _mb(props.total_memory),
                "free MiB (all processes)": _mb(free),
                "total MiB (driver)": _mb(total),
                "multiprocessors": props.multi_processor_count,
                "current inside torch.cuda.device(index)": current,
                # The build must contain kernels for the card's architecture.
                "arch in this build": f"sm_{major}{minor}" in torch.cuda.get_arch_list(),
                "bf16 autocast supported": torch.cuda.is_bf16_supported(),
                "TF32 supported": torch.cuda.is_tf32_supported(),
                "runtime initialized": torch.cuda.is_initialized(),
            }
        )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(cuda_devices())
