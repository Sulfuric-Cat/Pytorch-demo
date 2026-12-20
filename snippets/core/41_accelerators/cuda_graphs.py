"""torch.cuda: CUDA graphs

From torch-tour core/41, Accelerators and device memory. Runs on its own; needs torch.

Generated from src/torch_tour/core/t41_accelerators.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def cuda_graphs(batch: int = 16, replays: int = 5) -> dict[str, Any]:
    """Capture a model's forward pass as a CUDA graph and replay it (beta).

    One graph launch replaces hundreds of kernel launches, which helps most when
    the model is made of many small operators. The captured tensors are fixed:
    new inputs are copied into `static_input`, results are read from
    `static_output`.
    """
    torch.cuda.manual_seed_all(0)
    model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 8)).cuda().eval()
    static_input = torch.randn(batch, 64, device="cuda")

    graph = torch.cuda.CUDAGraph()
    with torch.no_grad():
        # Warm up on a side stream first: lazy initialization (cuBLAS handles,
        # allocator growth) must not happen during capture.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                model(static_input)
        torch.cuda.current_stream().wait_stream(side)
        with torch.cuda.graph(graph):
            static_output = model(static_input)

        errors = []
        for _ in range(replays):
            fresh = torch.randn(batch, 64, device="cuda")
            static_input.copy_(fresh)
            graph.replay()
            errors.append((static_output - model(fresh)).abs().max().item())

    # make_graphed_callables does warm-up and capture for you and returns a
    # callable that replays, including the backward pass for training.
    graphed = torch.cuda.make_graphed_callables(
        nn.Linear(64, 8).cuda(), (torch.randn(batch, 64, device="cuda"),)
    )
    sample = torch.randn(batch, 64, device="cuda")
    return {
        "replays": replays,
        "largest difference to the eager result": max(errors),
        "make_graphed_callables output shape": tuple(graphed(sample).shape),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(cuda_graphs())
