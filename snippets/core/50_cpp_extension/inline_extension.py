"""load_inline: C++ from a string

From torch-tour core/50, C++ extensions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t50_cpp_extension.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import torch
from torch.utils.cpp_extension import is_ninja_available, load_inline


class Unavailable(RuntimeError):
    """A feature cannot run on this machine. `reason` says why, `fix` how to enable it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(reason if not fix else f"{reason} {fix}")
        self.reason = reason
        self.fix = fix


def _require_ninja() -> None:
    """JIT builds (load, load_inline) always go through ninja."""
    if not is_ninja_available():
        raise Unavailable(
            "torch.utils.cpp_extension.load and load_inline need the ninja build tool, "
            "which was not found.",
            "Install it with `uv sync --extra cpp` (keep your cpu or cuda extra).",
        )


def _unique(prefix: str) -> str:
    """A fresh extension name per build.

    A name that was already built in this process maps to an already loaded
    library: Python cannot unload an extension, and a TORCH_LIBRARY namespace
    can be registered only once. A new name per build lets the demo rerun.
    """
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _build_dir() -> tempfile.TemporaryDirectory:
    """A throwaway build folder.

    On Windows a loaded DLL cannot be deleted, so cleanup errors are ignored
    there instead of failing the demo after it worked.
    """
    return tempfile.TemporaryDirectory(ignore_cleanup_errors=True)


def _decayed_sum_python(values: list[float], decay: float) -> list[float]:
    """The reference: y[i] = decay * y[i-1] + x[i]. Each step needs the previous
    one, so there is no tensor op that does it in one call."""
    out, acc = [], 0.0
    for v in values:
        acc = decay * acc + v
        out.append(acc)
    return out


def _best_of(fn: Any, repeats: int = 5) -> float:
    """Fastest of a few runs in microseconds: the least disturbed by other load."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1e6)
    return min(times)


_INLINE_SOURCE = r"""
// The same loop as the Python reference, over a raw accessor.
torch::Tensor decayed_sum(torch::Tensor x, double decay) {
  TORCH_CHECK(x.dim() == 1, "decayed_sum expects a 1-D tensor, got ", x.dim(), " dims");
  TORCH_CHECK(x.scalar_type() == torch::kDouble, "decayed_sum expects float64");
  auto out = torch::empty_like(x);
  auto in = x.accessor<double, 1>();
  auto acc_out = out.accessor<double, 1>();
  double acc = 0.0;
  for (int64_t i = 0; i < x.size(0); ++i) {
    acc = decay * acc + in[i];
    acc_out[i] = acc;
  }
  return out;
}
"""


def inline_extension(n: int = 20000, decay: float = 0.9, seed: int = 0) -> dict[str, Any]:
    """Compile a C++ function into a temporary folder and call it like a Python one.

    load_inline adds #include <torch/extension.h> and pybind11 bindings for
    the names in `functions`, writes main.cpp, and asks ninja to build it. The
    first build of a source takes tens of seconds: torch's headers are large.
    """
    _require_ninja()
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, generator=gen, dtype=torch.float64)
    name = _unique("tour_inline")
    with _build_dir() as tmp:
        start = time.perf_counter()
        module = load_inline(
            name=name,
            cpp_sources=_INLINE_SOURCE,
            # A dict maps each function to its Python docstring.
            functions={"decayed_sum": "y[i] = decay * y[i-1] + x[i], in C++"},
            build_directory=tmp,
            # Keep the floating-point steps exactly as written. Without this,
            # GCC may fuse `decay * acc + in[i]` into one FMA instruction, which
            # rounds once instead of twice and no longer matches Python's loop
            # bit for bit. MSVC does not fuse under its default /fp:precise.
            extra_cflags=["-O2", "-ffp-contract=off"] if sys.platform != "win32" else ["/O2"],
        )
        build_seconds = time.perf_counter() - start
        files = sorted(p.name for p in Path(tmp).iterdir())
        # build.ninja holds the exact compiler command, flags included.
        ninja_text = (Path(tmp) / "build.ninja").read_text()
    flags = next((line for line in ninja_text.splitlines() if line.startswith("cflags")), "")

    result = module.decayed_sum(x, decay)
    values = x.tolist()
    expected = torch.tensor(_decayed_sum_python(values, decay), dtype=torch.float64)
    try:
        # TORCH_CHECK failures arrive as Python RuntimeErrors with the message.
        module.decayed_sum(x.float(), decay)
        error = "none"
    except RuntimeError as err:
        error = f"RuntimeError: {str(err).splitlines()[0]}"
    return {
        "module name": module.__name__,
        "build seconds": round(build_seconds, 1),
        "files in the build folder": files,
        "compile flags (from build.ninja)": flags.removeprefix("cflags = "),
        "docstring": module.decayed_sum.__doc__.strip().splitlines()[-1],
        # Same operations in the same order on doubles: identical results.
        "equal to the Python loop": torch.equal(result, expected),
        "first values": result[:4].tolist(),
        # Timings are noisy on a shared machine; they are reported, not tested.
        "C++ call (us)": round(_best_of(lambda: module.decayed_sum(x, decay)), 1),
        "Python loop (us)": round(_best_of(lambda: _decayed_sum_python(values, decay)), 1),
        "float32 input": error,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(inline_extension())
