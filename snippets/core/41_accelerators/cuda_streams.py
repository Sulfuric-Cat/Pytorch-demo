"""torch.cuda: streams and events

From torch-tour core/41, Accelerators and device memory. Runs on its own; needs torch.

Generated from src/torch_tour/core/t41_accelerators.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def cuda_streams(size: int = 1024) -> dict[str, Any]:
    """Run work on a second stream and time it with CUDA events."""
    x = torch.randn(size, size, device="cuda")
    side = torch.cuda.Stream()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    # Work queued before the block is on the default stream; make the side
    # stream wait for it, or it could read x before it is filled.
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        start.record()
        y = x @ x
        end.record()
        inside = torch.cuda.current_stream() == side
    # Without this the timing would be read before the kernel has run.
    torch.cuda.synchronize()
    return {
        "current stream inside the block is the side stream": inside,
        "current stream afterwards is the default stream": torch.cuda.current_stream()
        == torch.cuda.default_stream(),
        "GPU milliseconds for the matmul": round(start.elapsed_time(end), 4),
        "end.query()": end.query(),
        "result is finite": bool(torch.isfinite(y).all()),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(cuda_streams())
