"""Execution trace: a replayable record of every operator call

From torch-tour core/39, Profiler. Runs on its own; needs torch.

Generated from src/torch_tour/core/t39_profiler.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile


def _cnn(width: int = 8) -> nn.Sequential:
    """A CNN small enough to profile in milliseconds, with one layer of each common kind."""
    return nn.Sequential(
        nn.Conv2d(3, width, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(width, 2 * width, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(2 * width, 10),
    )


def execution_trace(batch: int = 4, size: int = 16) -> dict[str, Any]:
    """ExecutionTraceObserver stores each call with its argument shapes and types.

    A profile answers "how long did it take"; an execution trace answers "what
    exactly was called", in enough detail for benchmark tools to replay the
    workload without the model code.
    """
    model = _cnn()
    x = torch.randn(batch, 3, size, size)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "execution_trace.json"
        # Only one observer can exist per process, so it is always unregistered
        # again; that call also finishes the output file.
        observer = torch.profiler.ExecutionTraceObserver().register_callback(str(path))
        try:
            with profile(activities=[ProfilerActivity.CPU], execution_trace_observer=observer):
                model(x)
        finally:
            observer.unregister_callback()
        content = json.loads(path.read_text("utf-8"))
        conv = next(n for n in content["nodes"] if n["name"] == "aten::conv2d")
        return {
            "file bytes": path.stat().st_size,
            "top-level keys": sorted(content),
            "nodes": len(content["nodes"]),
            "conv2d input shapes": str(conv["inputs"]["shapes"][:3]),
            "conv2d input types": str(conv["inputs"]["types"][:3]),
        }


if __name__ == "__main__":
    from pprint import pprint

    pprint(execution_trace())
