"""collect_env: the report for bug reports

From torch-tour core/40, Benchmarking, threads and backends. Runs on its own; needs torch.

Generated from src/torch_tour/core/t40_benchmark_backends.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

from torch.utils import collect_env


def environment_report() -> dict[str, Any]:
    """What `python -m torch.utils.collect_env` gathers, as a dict.

    It shells out to pip, the compiler and (where present) nvidia-smi, which is
    why it takes seconds and why issue templates ask for its output verbatim.
    """
    # Same data as the command line tool, before it is formatted as text.
    info = collect_env.get_env_info()
    keep = (
        "torch_version",
        "is_debug_build",
        "cuda_compiled_version",
        "os",
        "gcc_version",
        "clang_version",
        "cmake_version",
        "libc_version",
        "python_version",
        "is_cuda_available",
        "cudnn_version",
        "is_xpu_available",
        "is_xnnpack_available",
    )
    return {name: str(getattr(info, name)) for name in keep}


if __name__ == "__main__":
    from pprint import pprint

    pprint(environment_report())
