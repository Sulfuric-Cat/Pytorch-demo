"""Backend switches and verbose logs

From torch-tour core/40, Benchmarking, threads and backends. Runs on its own; needs torch.

Generated from src/torch_tour/core/t40_benchmark_backends.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import sys
import tempfile
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from torch.profiler import ProfilerActivity, profile


@contextlib.contextmanager
def _capture_stdout_fd() -> Iterator[list[str]]:
    """Collect what C libraries write to file descriptor 1 while the block runs.

    oneMKL and oneDNN print their verbose lines from C, past sys.stdout, so
    contextlib.redirect_stdout cannot see them. The descriptor itself is pointed
    at a temporary file and restored afterwards.
    """
    lines: list[str] = []

    def flush_c() -> None:
        # C keeps its own buffer; without flushing it the lines would arrive
        # after the descriptor has been restored.
        with contextlib.suppress(Exception):
            ctypes.CDLL(None).fflush(None)

    sys.stdout.flush()
    flush_c()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "stdout.txt"
        saved = os.dup(1)
        with open(path, "wb") as sink:
            os.dup2(sink.fileno(), 1)
            try:
                yield lines
            finally:
                flush_c()
                os.dup2(saved, 1)
                os.close(saved)
        lines.extend(path.read_text("utf-8", errors="replace").splitlines())


def backend_switches(size: int = 64) -> dict[str, Any]:
    """Turn backends off and on with context managers and watch which kernel runs."""
    b = torch.backends
    conv = torch.nn.Conv2d(3, 8, 3)
    image = torch.randn(2, 3, 16, 16)

    def conv_kernel() -> str:
        # The innermost convolution operator in a profile names the backend.
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            conv(image)
        names = [e.name for e in prof.events() if "conv" in e.name]
        return names[-1] if names else "?"

    out: dict[str, Any] = {"conv kernel by default": conv_kernel()}
    with warnings.catch_warnings():
        # Leaving the block re-applies a TF32 flag that only exists for Intel
        # GPUs; on other machines that prints a warning that does not matter here.
        warnings.simplefilter("ignore")
        # flags() is a context manager: the previous values come back on exit,
        # even if the block raises. Useful to prove a bug is in the backend.
        with b.mkldnn.flags(enabled=False):
            out["conv kernel with mkldnn.flags(enabled=False)"] = conv_kernel()
    out["mkldnn.enabled afterwards"] = b.mkldnn.enabled

    # NNPACK has the same pair: flags() for a block, set_flags() for good.
    with b.nnpack.flags(enabled=False):
        pass
    b.nnpack.set_flags(True)

    before = b.mha.get_fastpath_enabled()
    try:
        # The fast path skips autograd bookkeeping in eval mode. Switching it
        # off makes MultiheadAttention take the ordinary path, e.g. to debug a
        # difference between training and inference outputs.
        b.mha.set_fastpath_enabled(False)
        out["mha fast path after set_fastpath_enabled(False)"] = b.mha.get_fastpath_enabled()
    finally:
        b.mha.set_fastpath_enabled(before)
    out["mha fast path restored"] = b.mha.get_fastpath_enabled()

    # The verbose context managers make the library print one line per call:
    # which routine, on how many threads, with which instruction set.
    x = torch.randn(size, size)
    if b.mkl.is_available():
        with _capture_stdout_fd() as mkl_lines, b.mkl.verbose(b.mkl.VERBOSE_ON):
            x @ x
        out["mkl.verbose lines"] = [line[:160] for line in mkl_lines if "SGEMM" in line][:2]
    if b.mkldnn.is_available():
        with _capture_stdout_fd() as dnn_lines, b.mkldnn.verbose(b.mkldnn.VERBOSE_ON):
            conv(image)
        out["mkldnn.verbose lines"] = [line[:160] for line in dnn_lines if ",exec," in line][:3]
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(backend_switches())
