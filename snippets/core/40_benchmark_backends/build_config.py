"""torch.__config__: how this build was compiled

From torch-tour core/40, Benchmarking, threads and backends. Runs on its own; needs torch.

Generated from src/torch_tour/core/t40_benchmark_backends.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import re
from typing import Any

import torch


def build_config() -> dict[str, Any]:
    """Parse torch.__config__.show() and parallel_info() into tables.

    These two strings are the first thing to attach to a performance bug report:
    they name the BLAS library, the vector instructions in use and the threading
    runtime, which together explain most CPU speed differences between machines.
    """
    libraries, settings = [], {}
    for line in torch.__config__.show().splitlines():
        line = line.strip().removeprefix("- ")
        if line.startswith("Build settings:"):
            # One long comma-separated list of KEY=VALUE pairs; compiler flag
            # values contain spaces but no ", " followed by an upper-case key.
            for pair in re.split(r", (?=[A-Z_0-9]+=)", line.removeprefix("Build settings: ")):
                key, _, value = pair.partition("=")
                settings[key] = value.strip().rstrip(",")
        elif line and not line.startswith("PyTorch built with"):
            libraries.append(line)

    parallel = {}
    for line in torch.__config__.parallel_info().splitlines():
        key, sep, value = line.strip().partition(" : ")
        if sep:
            parallel[key] = value
        elif line.startswith("ATen parallel backend"):
            parallel["ATen parallel backend"] = line.split(": ", 1)[1]
    short = {
        k: v for k, v in settings.items() if k.startswith(("USE_", "BLAS", "LAPACK", "BUILD_TYPE"))
    }
    return {
        "libraries": libraries,
        "settings": short,
        "compiler": settings.get("CXX_COMPILER", ""),
        "parallel": parallel,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(build_config())
