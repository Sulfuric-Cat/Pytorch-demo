"""Which backends does this build have?

From torch-tour core/43, Distributed basics on gloo. Runs on its own; needs torch.

Generated from src/torch_tour/core/t43_distributed.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import sys
from typing import Any

import torch
import torch.distributed as dist


def backends() -> list[dict[str, Any]]:
    """Availability of each communication backend in this build, with the reason."""
    # NCCL is NVIDIA's library: it is compiled only into CUDA builds for Linux.
    if sys.platform == "win32":
        nccl_why = "NCCL is not built for Windows; gloo is the backend there."
    elif not torch.backends.cuda.is_built():
        nccl_why = "This is a CPU-only build of torch; NCCL ships with CUDA builds for Linux."
    else:
        nccl_why = "Used for CUDA tensors."
    rows = [
        ("torch.distributed", dist.is_available(), "The package itself (USE_DISTRIBUTED=1)."),
        ("gloo", dist.is_gloo_available(), "TCP sockets, CPU tensors, every platform."),
        ("nccl", dist.is_nccl_available(), nccl_why),
        ("mpi", dist.is_mpi_available(), "Only when torch is built from source against MPI."),
        ("ucc", dist.is_ucc_available(), "Experimental; needs a build with UCC."),
        ("xccl", dist.is_xccl_available(), "Intel GPUs (XPU builds)."),
    ]
    table = [{"backend": name, "available": ok, "note": note} for name, ok, note in rows]
    # Backend is an enum of lowercase strings; calling it validates a name, so a
    # typo fails here instead of deep inside init_process_group.
    table.append(
        {
            "backend": "Backend('GLOO')",
            "available": dist.is_backend_available(dist.Backend("GLOO")),
            "note": f"parses to {dist.Backend('GLOO')!r}; Backend.NCCL is {dist.Backend.NCCL!r}",
        }
    )
    table.append(
        {
            "backend": "default for device 'cpu'",
            "available": True,
            "note": dist.get_default_backend_for_device("cpu"),
        }
    )
    return table


if __name__ == "__main__":
    from pprint import pprint

    pprint(backends())
