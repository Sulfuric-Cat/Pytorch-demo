"""A torch operator with TORCH_LIBRARY

From torch-tour core/50, C++ extensions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t50_cpp_extension.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import torch
from torch.utils.cpp_extension import is_ninja_available, load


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


_OPERATOR_SOURCE = r"""
// Only the headers the code needs: compiling torch/extension.h takes several
// times longer, and an operator library needs no pybind11 bindings.
#include <ATen/core/Tensor.h>
#include <ATen/ops/empty_like.h>
#include <torch/library.h>

namespace {

at::Tensor decayed_sum_cpu(const at::Tensor& x, double decay) {
  TORCH_CHECK(x.dim() == 1 && x.scalar_type() == at::kDouble,
              "decayed_sum expects a 1-D float64 tensor");
  at::Tensor out = at::empty_like(x);
  auto in = x.accessor<double, 1>();
  auto acc_out = out.accessor<double, 1>();
  double acc = 0.0;
  for (int64_t i = 0; i < x.size(0); ++i) {
    acc = decay * acc + in[i];
    acc_out[i] = acc;
  }
  return out;
}

}  // namespace

// The schema declares the operator once, for every device...
TORCH_LIBRARY(NAMESPACE, m) {
  m.def("decayed_sum(Tensor x, float decay) -> Tensor");
}

// ...and each backend registers its kernel. A CUDA version would add a
// TORCH_LIBRARY_IMPL(NAMESPACE, CUDA, m) block in a .cu file.
TORCH_LIBRARY_IMPL(NAMESPACE, CPU, m) {
  m.impl("decayed_sum", &decayed_sum_cpu);
}
"""


# Run in a fresh interpreter: load the compiled library by path, call the op.
_LOADER = """
import sys, torch
torch.ops.load_library(sys.argv[1])
op = getattr(torch.ops, sys.argv[2]).decayed_sum
x = torch.arange(1.0, 5.0, dtype=torch.float64)
print(op(x, 0.5).tolist())
"""


def custom_operator(decay: float = 0.5, check_in_new_process: bool = True) -> dict[str, Any]:
    """Build an operator library from a .cpp file with load(), then load the same
    file in a new process with torch.ops.load_library.

    Unlike a pybind11 function, an operator goes through the dispatcher: it has
    a schema, per-device kernels, and appears under torch.ops.<namespace>.
    """
    _require_ninja()
    namespace = _unique("tour_ops")
    with _build_dir() as tmp:
        source = Path(tmp) / "decayed_sum.cpp"
        source.write_text(_OPERATOR_SOURCE.replace("NAMESPACE", namespace))
        build = Path(tmp) / "build"
        build.mkdir()
        start = time.perf_counter()
        # is_python_module=False: build a plain shared library and load it
        # with torch.ops.load_library, which runs its registrations.
        load(
            name=namespace,
            sources=[str(source)],
            build_directory=str(build),
            is_python_module=False,
            # Keep the floating-point steps exactly as written. Without this,
            # GCC may fuse `decay * acc + in[i]` into one FMA instruction, which
            # rounds once instead of twice and no longer matches Python's loop
            # bit for bit. MSVC does not fuse under its default /fp:precise.
            extra_cflags=["-O2", "-ffp-contract=off"] if sys.platform != "win32" else ["/O2"],
        )
        build_seconds = time.perf_counter() - start
        library = next(p for p in build.iterdir() if p.suffix in (".so", ".pyd", ".dll", ".dylib"))
        op = getattr(torch.ops, namespace).decayed_sum
        x = torch.arange(1.0, 5.0, dtype=torch.float64)
        out: dict[str, Any] = {
            "build seconds": round(build_seconds, 1),
            "library": library.name,
            "schema": str(op.default._schema),
            f"torch.ops.{namespace}.decayed_sum(x, {decay})": op(x, decay).tolist(),
            "Python reference": _decayed_sum_python(x.tolist(), decay),
        }
        try:
            # Only a CPU kernel exists. The meta device (shapes without data),
            # which torch.compile and export trace with, has none: that is what
            # torch.library.register_fake adds for a real operator.
            op(x.to("meta"), decay)
            out["on the meta device"] = "worked"
        except NotImplementedError as err:
            out["on the meta device"] = f"NotImplementedError: {str(err).splitlines()[0][:150]}"
        if check_in_new_process:
            # A new interpreter knows nothing of this build: loading the file
            # is all it takes, which is how a deployed library is used.
            done = subprocess.run(
                [sys.executable, "-c", _LOADER, str(library), namespace],
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            out["new process, torch.ops.load_library"] = (
                done.stdout.strip() if done.returncode == 0 else done.stderr.strip()[-300:]
            )
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(custom_operator())
