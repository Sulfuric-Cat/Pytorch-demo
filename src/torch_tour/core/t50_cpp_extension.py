"""core/50 · C++ extensions.

Some work does not vectorize: a loop where each step needs the previous result
runs at Python speed no matter how it is written with tensor ops. A C++
extension moves that loop into compiled code, either built on the fly
(load / load_inline, compiled with ninja the first time it is needed) or
ahead of time with setuptools (CppExtension and BuildExtension). Registering
the function as a torch operator puts it under torch.ops and the dispatcher,
the form torch.compile and export can work with.

Docs: https://docs.pytorch.org/docs/2.15/cpp_extension.html
      https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import torch
import torch.utils.cpp_extension as cpp
from torch.utils.cpp_extension import (
    BuildExtension,
    CppExtension,
    CUDAExtension,
    SyclExtension,
    get_compiler_abi_compatibility_and_version,
    include_paths,
    is_ninja_available,
    library_paths,
    load,
    load_inline,
    verify_ninja_availability,
)

from torch_tour.env import Unavailable, capability
from torch_tour.registry import Api, Topic, demo

TOPIC = Topic(
    id="core/50",
    title="C++ extensions",
    summary=(
        "Compile a C++ function at runtime with load_inline and call it from Python, "
        "build a torch operator from a source file with TORCH_LIBRARY and load it with "
        "torch.ops.load_library, and set up the ahead-of-time setup.py route."
    ),
    apis=(
        Api("torch.utils.cpp_extension.load_inline"),
        Api("torch.utils.cpp_extension.load"),
        Api("torch.utils.cpp_extension.include_paths"),
        Api("torch.utils.cpp_extension.library_paths"),
        Api("torch.utils.cpp_extension.get_compiler_abi_compatibility_and_version"),
        Api("torch.utils.cpp_extension.verify_ninja_availability"),
        Api("torch.utils.cpp_extension.is_ninja_available"),
        Api("torch.utils.cpp_extension.CppExtension"),
        Api("torch.utils.cpp_extension.CUDAExtension"),
        Api("torch.utils.cpp_extension.SyclExtension"),
        Api("torch.utils.cpp_extension.BuildExtension"),
        Api("torch.ops.load_library"),
    ),
    requires=("compiler",),
    docs=(
        "https://docs.pytorch.org/docs/2.15/cpp_extension.html",
        "https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html",
        "https://docs.pytorch.org/tutorials/advanced/cpp_extension.html",
    ),
)


def _compiler_name() -> str:
    """The compiler cpp_extension will call: $CXX if set, else c++ (cl on Windows)."""
    return os.environ.get("CXX", "cl" if sys.platform == "win32" else "c++")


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


@demo("The toolchain cpp_extension uses")
def toolchain() -> dict[str, Any]:
    """What a build on this machine would use, without building anything."""
    compiler = _compiler_name()
    # (compatible, version). The docs describe the flag as "likely
    # incompatible", but True means the compiler passed the check.
    compatible, version = get_compiler_abi_compatibility_and_version(compiler)
    try:
        verify_ninja_availability()
        ninja = "found"
    except RuntimeError as err:
        ninja = f"RuntimeError: {err}"
    return {
        "compiler (CXX, else the platform default)": compiler,
        "found by the compiler capability": capability("compiler").detail,
        "ABI-compatible with torch": compatible,
        "compiler version": str(version),
        "is_ninja_available()": is_ninja_available(),
        "ninja path": shutil.which("ninja") or "",
        "verify_ninja_availability()": ninja,
        # Passed as -I to every compile: torch's C++ headers and the
        # torch/csrc/api headers that contain torch/torch.h.
        "include_paths()": include_paths(),
        # Passed as -L: where libc10, libtorch_cpu and libtorch_python live.
        "library_paths()": library_paths(),
        # Where load() builds when no build_directory is given (overridable
        # with TORCH_EXTENSIONS_DIR). Not on the docs page, which says
        # <tmp>/torch_extensions; the installed version uses the user cache.
        "default build root": cpp.get_default_build_root(),
        "TORCH_EXTENSIONS_DIR": os.environ.get("TORCH_EXTENSIONS_DIR", "(not set)"),
        # ninja runs #CPUs + 2 jobs unless MAX_JOBS says otherwise.
        "MAX_JOBS": os.environ.get("MAX_JOBS", "(not set)"),
    }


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


@demo("load_inline: C++ from a string", slow=True, requires=("compiler",), fast={"n": 1000})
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


@demo("A torch operator with TORCH_LIBRARY", slow=True, requires=("compiler",))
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


@demo("Ahead of time: setup.py with CppExtension and BuildExtension")
def setup_py_route() -> dict[str, Any]:
    """Construct the objects a setup.py passes to setuptools, without building.

    The JIT route compiles on the user's machine at first use; the setup.py
    route compiles once when the package is built and ships the binary, so
    users need no compiler at all.
    """
    extension = CppExtension(
        name="tour_ext",
        sources=["tour_ext.cpp"],
        extra_compile_args={"cxx": ["-O2"]},
    )
    out: dict[str, Any] = {
        "CppExtension type": f"{type(extension).__module__}.{type(extension).__name__}",
        # CppExtension only pre-fills the torch include and library paths and
        # the libraries to link: it is a normal setuptools Extension.
        "language": extension.language,
        "libraries": extension.libraries,
        "include_dirs": extension.include_dirs,
        "library_dirs": extension.library_dirs,
    }
    # CUDAExtension and SyclExtension look for their toolkits as soon as they
    # are constructed, so on a machine without them they fail right here.
    for name, factory, sources in (
        ("CUDAExtension", CUDAExtension, ["tour_ext.cpp", "tour_kernel.cu"]),
        ("SyclExtension", SyclExtension, ["tour_ext.cpp", "tour_kernel.sycl"]),
    ):
        try:
            other = factory(name="tour_gpu", sources=sources)
            out[name] = f"constructed; libraries {other.libraries}"
        except (OSError, RuntimeError) as err:
            out[name] = f"{type(err).__name__}: {str(err).splitlines()[0][:120]}"
    # BuildExtension is a build_ext command class; with_options returns a
    # subclass with different defaults, e.g. without ninja.
    without_ninja = BuildExtension.with_options(use_ninja=False)
    out["BuildExtension is a"] = BuildExtension.__mro__[1].__name__
    out["with_options(use_ninja=False)"] = without_ninja.__name__
    out["setup.py"] = (
        "from setuptools import setup\n"
        "from torch.utils.cpp_extension import BuildExtension, CppExtension\n\n"
        "setup(\n"
        '    name="tour_ext",\n'
        '    ext_modules=[CppExtension("tour_ext", ["tour_ext.cpp"])],\n'
        '    cmdclass={"build_ext": BuildExtension},\n'
        ")"
    )
    # torch must be importable while setup.py runs, so it belongs in the
    # build requirements, and the wheel is tied to that torch version.
    out["pyproject.toml"] = '[build-system]\nrequires = ["setuptools", "torch"]'
    return out


@demo("What a build needs on each platform")
def platform_requirements() -> list[dict[str, str]]:
    """The pieces outside Python that a C++ extension build depends on."""
    # Other Unix systems behave like Linux here, hence the fallback.
    here = {"win32": "Windows", "darwin": "macOS"}.get(sys.platform, "Linux")
    rows = [
        {
            "platform": "Linux",
            "compiler": "g++ or clang++ with C++20 support (CXX overrides the choice)",
            "build tool": "ninja for load/load_inline (pip install ninja)",
            "notes": "the default; the ABI check expects gcc-compatible compilers",
        },
        {
            "platform": "Windows",
            "compiler": "MSVC cl.exe from Visual Studio Build Tools (C++ workload)",
            "build tool": "ninja",
            "notes": "cl.exe is on PATH only in a Developer PowerShell or after vcvars64.bat; "
            "a loaded .pyd cannot be deleted until the process exits",
        },
        {
            "platform": "macOS",
            "compiler": "clang++ from the Xcode command line tools",
            "build tool": "ninja",
            "notes": "no CUDA; Metal kernels need Objective-C++ (.mm) sources",
        },
        {
            "platform": "any, with CUDA",
            "compiler": "the host compiler above plus nvcc from the CUDA toolkit",
            "build tool": "ninja",
            "notes": "CUDA_HOME locates the toolkit; TORCH_CUDA_ARCH_LIST picks GPU targets",
        },
    ]
    # Mark the row that applies, so the table answers "what do I need here?".
    for row in rows:
        row["this machine"] = "yes" if row["platform"] == here else ""
    return rows
