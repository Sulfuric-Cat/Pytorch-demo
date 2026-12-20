"""Exporting a trace: Chrome JSON, stacks, metadata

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


def export_traces(batch: int = 8, size: int = 32) -> dict[str, Any]:
    """Write the trace to files that other tools read, and report what is in them."""
    model = _cnn()
    x = torch.randn(batch, 3, size, size)
    model(x)

    # Stack export only produces output when Kineto runs in verbose mode. The
    # switch lives in the experimental config, which has no stability guarantee.
    verbose = torch._C._profiler._ExperimentalConfig(verbose=True)
    with profile(
        activities=[ProfilerActivity.CPU], with_stack=True, experimental_config=verbose
    ) as prof:
        # Metadata ends up as top-level keys of the JSON file: a place for the
        # git commit or the hyperparameters of the run that was profiled.
        prof.add_metadata("model", "small CNN")
        prof.add_metadata_json("config", json.dumps({"batch": batch, "size": size}))
        model(x).sum().backward()

    out: dict[str, Any] = {"trace id": prof.get_trace_id()}
    with tempfile.TemporaryDirectory() as folder:
        trace = Path(folder) / "trace.json"
        prof.export_chrome_trace(str(trace))
        content = json.loads(trace.read_text("utf-8"))
        out["chrome trace bytes"] = trace.stat().st_size
        out["trace events"] = len(content["traceEvents"])
        out["metadata: model"] = content["model"]
        out["metadata: config"] = content["config"]
        out["how to open"] = "drag the file into https://ui.perfetto.dev or chrome://tracing"
        # A profile hands its trace over once: a second export of the same
        # profile fails, so export to one file and copy it if you need two.
        try:
            prof.export_chrome_trace(str(Path(folder) / "again.json"))
            out["second export of the same profile"] = "worked"
        except RuntimeError as err:
            out["second export of the same profile"] = f"RuntimeError: {err}"

        # One line per distinct stack with its accumulated self time: the input
        # format of flame graph tools (flamegraph.pl, speedscope).
        stacks = Path(folder) / "stacks.txt"
        prof.export_stacks(str(stacks), metric="self_cpu_time_total")
        lines = stacks.read_text("utf-8").splitlines()
        out["export_stacks lines"] = len(lines)
        out["deepest stack line"] = max(lines, key=lambda s: s.count(";"), default="")[-160:]
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(export_traces())
