"""xeon.run_cpu: the launcher for Intel Xeon inference

From torch-tour core/40, Benchmarking, threads and backends. Runs on its own; needs only the standard library.

Generated from src/torch_tour/core/t40_benchmark_backends.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import argparse
from typing import Any


def xeon_launcher() -> dict[str, Any]:
    """List the options of `python -m torch.backends.xeon.run_cpu`.

    The module is a command-line launcher, not a library: it starts your script
    with thread affinity (numactl/taskset), a faster allocator and one process
    per group of cores. Only its argument parser is built here; nothing is launched.
    """
    # Imported here because torch.backends does not load this submodule itself.
    from torch.backends.xeon import run_cpu

    parser = argparse.ArgumentParser(prog="python -m torch.backends.xeon.run_cpu")
    # create_args adds the launcher's options to a parser that you pass in.
    run_cpu.create_args(parser)
    options = [
        {"option": ", ".join(a.option_strings), "default": str(a.default)}
        for a in parser._actions
        if a.option_strings and a.dest != "help"
    ]
    parsed = parser.parse_args(["--ninstances", "2", "--latency-mode", "infer.py"])
    return {
        "options": options,
        "example": "python -m torch.backends.xeon.run_cpu --ninstances 2 --latency-mode infer.py",
        "parsed ninstances / latency_mode / program": (
            f"{parsed.ninstances} / {parsed.latency_mode} / {parsed.program}"
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(xeon_launcher())
