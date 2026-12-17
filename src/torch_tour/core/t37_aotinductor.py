"""core/37 · AOTInductor.

AOTInductor compiles an ExportedProgram ahead of time into a shared library and
packs it, with its metadata, into a .pt2 zip archive. Loading that package needs
torch (or only libtorch from C++) but not the Python code of the model, and no
compilation happens at load time. It is the deployment end of torch.export:
torch.compile optimizes inside a running Python program, AOTInductor produces an
artifact for another process, machine or language.

Docs: https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_aot_inductor.html
      https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/pt2_archive.html
      https://docs.pytorch.org/docs/2.15/nativert.html
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import torch
import torch._inductor
from torch import nn
from torch.export import Dim
from torch.export.pt2_archive import is_pt2_package

from torch_tour.env import missing, pick_device
from torch_tour.registry import Api, Topic, demo

_GUIDE = "https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler"

TOPIC = Topic(
    id="core/37",
    title="AOTInductor",
    summary=(
        "Compiling an exported program ahead of time into a .pt2 package with "
        "aoti_compile_and_package, loading it with aoti_load_package, dynamic batch sizes "
        "and their run-time checks, compile options, swapping weights, and running the "
        "package in a fresh process that has none of the model's Python code."
    ),
    apis=(
        Api(
            "torch._inductor.aoti_compile_and_package",
            url=f"{_GUIDE}/torch.compiler_aot_inductor.html",
        ),
        Api("torch._inductor.aoti_load_package", url=f"{_GUIDE}/torch.compiler_aot_inductor.html"),
        Api("torch.export.export"),
        Api("torch.export.Dim"),
        Api("torch.export.pt2_archive.is_pt2_package"),
        Api("torch.compile"),
        Api("torch.compiler.reset"),
    ),
    docs=(
        f"{_GUIDE}/torch.compiler_aot_inductor.html",
        f"{_GUIDE}/export/pt2_archive.html",
        f"{_GUIDE}/torch.compiler_aot_inductor_minifier.html",
        "https://docs.pytorch.org/docs/2.15/nativert.html",
    ),
)


def _mlp(hidden: int = 16) -> nn.Module:
    return nn.Sequential(nn.Linear(8, hidden), nn.ReLU(), nn.Linear(hidden, 4)).eval()


def _device() -> torch.device:
    # The AOTInductor guide covers CPU, CUDA and Intel GPU (XPU). Other
    # accelerators fall back to the CPU rather than fail half-way through.
    device = pick_device()
    return device if device.type in ("cpu", "cuda", "xpu") else torch.device("cpu")


def _compile(
    program: torch.export.ExportedProgram, folder: Path, configs: dict[str, Any] | None = None
) -> tuple[str, float]:
    """Compile and package into `folder`; returns the package path and the seconds taken."""
    start = time.perf_counter()
    try:
        # package_path must be a str: in 2.15 a pathlib.Path compiles fine but
        # then fails an internal check ("expected res == package_path").
        path = torch._inductor.aoti_compile_and_package(
            program, package_path=str(folder / "model.pt2"), inductor_configs=configs
        )
    finally:
        # Compilation leaves dynamo and inductor state behind in this process.
        torch.compiler.reset()
    return path, time.perf_counter() - start


def _entries(path: str) -> list[dict[str, Any]]:
    """The files inside a .pt2 package, with what each one is for."""
    kinds = {
        ".so": "compiled model (shared library)",
        ".dll": "compiled model (shared library)",
        ".cpp": "generated C++ source, kept for reading",
        ".json": "metadata",
        ".blob": "weights",
    }
    rows = []
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            name = info.filename
            kind = next((v for k, v in kinds.items() if name.endswith(k)), "archive bookkeeping")
            if "/weights/" in name:
                kind = "weights"
            # Generated files are named by a content hash; shorten it for display.
            short = "/".join(
                part if len(part) < 40 else part[:8] + "…" + part[part.index(".") :]
                for part in name.split("/")
            )
            rows.append({"entry": short, "bytes": info.file_size, "what": kind})
    return rows


@demo("Compile, package and load", slow=True, requires=("inductor",))
def compile_and_load(hidden: int = 16, batch: int = 3) -> dict[str, Any]:
    """Export an MLP with a dynamic batch, compile it to a .pt2 and run the package."""
    device = _device()
    torch.manual_seed(0)
    model = _mlp(hidden).to(device)
    x = torch.randn(batch, 8, device=device)
    # Sizes are baked in unless declared dynamic, exactly as for torch.export.
    program = torch.export.export(model, (x,), dynamic_shapes=({0: Dim("batch", min=1, max=64)},))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        path, seconds = _compile(program, Path(folder))
        size = Path(path).stat().st_size
        entries = _entries(path)
        start = time.perf_counter()
        compiled = torch._inductor.aoti_load_package(path)
        load_ms = (time.perf_counter() - start) * 1000
        # A package can also be loaded from its unzipped folder.
        unpacked = Path(folder) / "unpacked"
        with zipfile.ZipFile(path) as archive:
            archive.extractall(unpacked)
        from_folder = torch._inductor.aoti_load_package(str(unpacked))
        with torch.no_grad():
            batches = {}
            for rows in (batch, 1, 17, 64):
                xb = torch.randn(rows, 8, device=device)
                batches[f"batch {rows}"] = torch.allclose(compiled(xb), model(xb), atol=1e-5)
            same_folder = torch.allclose(from_folder(x), compiled(x))
        # On Windows, torch 2.15's is_pt2_package returns False even for a
        # valid package: it splits zip entry names on os.path.sep, a backslash
        # there, while zip names always use "/".
        recognised = is_pt2_package(path)
        metadata = compiled.get_metadata()
        constants = compiled.get_constant_fqns()
        del compiled, from_folder  # release the shared libraries before the folder goes
    return {
        "device": str(device),
        "aoti_compile_and_package returned": f"{type(path).__name__} ending in {Path(path).name!r}",
        "compile seconds": round(seconds, 2),
        "load milliseconds": round(load_ms, 2),
        "package bytes": size,
        "is_pt2_package": recognised,
        "package entries": entries,
        "output equals eager, per batch size": batches,
        "loaded from the unzipped folder: same output": same_folder,
        "get_metadata()": metadata,
        # Weights the runtime can replace (see the weights demo). Tensors with
        # only a few elements may be missing: inductor inlines them into the code.
        "get_constant_fqns()": constants,
    }


# The program run in the fresh process. It imports torch and nothing else: no
# torch_tour, no nn.Module subclass. Everything it needs is in the package.
_CHILD = r"""
import sys
import torch

package, inputs, device = sys.argv[1], sys.argv[2], sys.argv[3]
model = torch._inductor.aoti_load_package(package)
results = {}
for name, x in torch.load(inputs).items():
    try:
        results[name] = model(x.to(device)).cpu()
    except Exception as err:
        results[name] = f"{type(err).__name__}: {str(err).splitlines()[0]}"
results["modules from torch_tour"] = sorted(m for m in sys.modules if m.startswith("torch_tour"))
torch.save(results, inputs + ".out")
"""


@demo("A fresh process, and checking inputs at run time", slow=True, requires=("inductor",))
def fresh_process(low: int = 1, high: int = 64) -> dict[str, Any]:
    """Load the package in a new Python process, with and without input checks.

    `low` and `high` are the bounds of the dynamic batch dimension.
    """
    device = _device()
    torch.manual_seed(0)
    model = _mlp().to(device)
    x = torch.randn(max(low, 3), 8, device=device)
    program = torch.export.export(
        model, (x,), dynamic_shapes=({0: Dim("batch", min=low, max=high)},)
    )
    generator = torch.Generator().manual_seed(1)
    inputs = {
        f"batch {rows}": torch.randn(rows, 8, generator=generator)
        for rows in sorted({0, 1, max(low, 3), high, high + 1, 2 * high})
    }
    runs = {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        path, _ = _compile(program, Path(folder))
        file = Path(folder) / "inputs.pt"
        torch.save(inputs, file)
        for checks in ("0", "1"):
            # The generated code reads AOTI_RUNTIME_CHECK_INPUTS once per
            # process, so it is set in the child's environment only: this
            # process and its environment stay unchanged.
            env = dict(os.environ, AOTI_RUNTIME_CHECK_INPUTS=checks)
            done = subprocess.run(
                [sys.executable, "-c", _CHILD, path, str(file), str(device)],
                capture_output=True,
                text=True,
                env=env,
                timeout=600,
            )
            if done.returncode != 0:
                runs[checks] = {"child failed": done.stderr.strip().splitlines()[-1:]}
                continue
            runs[checks] = torch.load(str(file) + ".out")
    with torch.no_grad():
        expected = {name: model(t.to(device)).cpu() for name, t in inputs.items()}

    def describe(result: Any, name: str) -> str:
        if isinstance(result, str):
            return result
        return f"ok {tuple(result.shape)}, equals eager: {torch.allclose(result, expected[name])}"

    rows = [
        {
            "input": name,
            "AOTI_RUNTIME_CHECK_INPUTS=0 (default)": describe(runs["0"].get(name), name),
            "AOTI_RUNTIME_CHECK_INPUTS=1": describe(runs["1"].get(name), name),
        }
        for name in inputs
        if "child failed" not in runs["0"] and "child failed" not in runs["1"]
    ]
    return {
        "declared range": f"{low} <= batch <= {high}",
        "runs in the child process": rows or [{"child failed": str(runs["0"]) + str(runs["1"])}],
        "torch_tour modules the child imported": runs["0"].get("modules from torch_tour"),
    }


@demo("inductor_configs: which weights can be swapped later", slow=True, requires=("inductor",))
def swap_weights(keep_constants: bool = True) -> dict[str, Any]:
    """Compile once, then load the weights of a second model into the compiled package.

    `keep_constants` sets the inductor option always_keep_tensor_constants.
    """
    device = _device()
    torch.manual_seed(0)
    model, retrained = _mlp().to(device), _mlp().to(device)
    x = torch.randn(3, 8, device=device)
    program = torch.export.export(model, (x,))
    # inductor_configs takes the same options as torch._inductor.config.
    # By default inductor writes tiny tensors (here the 4 numbers of the last
    # bias) into the generated code as literals. They are then no longer
    # weights, and nothing can replace them after compilation.
    configs = {"always_keep_tensor_constants": keep_constants}
    passed = dict(configs)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        path, _ = _compile(program, Path(folder), configs)
        compiled = torch._inductor.aoti_load_package(path)
        names = compiled.get_constant_fqns()
        state = retrained.state_dict()
        try:
            # check_full_update=True insists that every weight gets a value.
            compiled.load_constants(state, check_full_update=True)
            outcome = "loaded"
        except RuntimeError as err:
            outcome = f"RuntimeError: {str(err).splitlines()[0]}"
        with torch.no_grad():
            out = compiled(x)
            result = {
                "equals the original model": torch.allclose(out, model(x), atol=1e-5),
                "equals the retrained model": torch.allclose(out, retrained(x), atol=1e-5),
            }
        del compiled
    return {
        "inductor_configs passed": passed,
        # aoti_compile_and_package adds its own entries to the caller's dict.
        "the same dict after the call": configs,
        "get_constant_fqns()": sorted(names),
        "state_dict keys": sorted(state),
        "load_constants(retrained.state_dict())": outcome,
        "afterwards the package output": result,
    }


def _best_ms(fn: Any, x: torch.Tensor, repeats: int) -> float:
    times = []
    with torch.no_grad():
        fn(x)  # warm-up: first-call allocations are not what is being compared
        for _ in range(repeats):
            start = time.perf_counter()
            fn(x)
            if x.device.type != "cpu":
                torch.accelerator.synchronize()
            times.append((time.perf_counter() - start) * 1000)
    # The minimum is the least disturbed by other work on a shared machine.
    return min(times)


@demo(
    "Latency: eager, AOTInductor and torch.compile",
    slow=True,
    requires=("inductor",),
    fast={"repeats": 5},
)
def latency(
    hidden: int = 256, batches: str = "1,32,256", repeats: int = 50, freezing: bool = False
) -> dict[str, Any]:
    """Best milliseconds per call for the same MLP, three ways. Reported, not asserted.

    `batches` is a comma-separated list of batch sizes. `freezing` is the
    inductor option the AOTInductor guide recommends for CPU inference
    (TORCHINDUCTOR_FREEZING=1): weights become constants that can be
    pre-packed into the layout the CPU kernels prefer.
    """
    device = _device()
    torch.manual_seed(0)
    model = _mlp(hidden).to(device)
    sizes = [int(b) for b in batches.split(",")]
    program = torch.export.export(
        model,
        (torch.randn(4, 8, device=device),),
        dynamic_shapes=({0: Dim("batch", min=1, max=max(*sizes, 4))},),
    )
    timings: dict[str, dict[str, float]] = {}
    note = ""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        # The option is passed per call instead of through the environment
        # variable, so no global setting changes.
        path, seconds = _compile(program, Path(folder), {"freezing": freezing})
        aot = torch._inductor.aoti_load_package(path)
        # torch.compile needs a working inductor here, which is more than a C++
        # compiler (headers, and Triton on a GPU); without it the column is left out.
        gap = missing("inductor")
        jit = torch.compile(model, dynamic=True) if gap is None else None
        if gap is not None:
            note = f"torch.compile column skipped: {gap.reason}"
        try:
            for rows in sizes:
                x = torch.randn(rows, 8, device=device)
                row = {
                    "eager": _best_ms(model, x, repeats),
                    "AOTInductor": _best_ms(aot, x, repeats),
                }
                if jit is not None:
                    row["torch.compile"] = _best_ms(jit, x, repeats)
                timings[f"batch {rows}"] = row
        finally:
            torch.compiler.reset()
        del aot
    return {
        "device": str(device),
        "freezing": freezing,
        "milliseconds per call (best of repeats)": timings,
        "AOT compile seconds (paid once, before deployment)": round(seconds, 2),
        "note": note
        or "Small models are dominated by per-call overhead; differences of a few "
        "microseconds are noise on a shared machine.",
    }


@demo("Where AOTInductor fits")
def where_it_fits() -> list[dict[str, str]]:
    """torch.compile, AOTInductor, ONNX and torch.nativert side by side."""
    return [
        {
            "question": "When is code generated?",
            "torch.compile": "at the first call, in the running process",
            "AOTInductor": "once, ahead of time (aoti_compile_and_package)",
            "ONNX export": "never: a runtime interprets or compiles the graph",
        },
        {
            "question": "Input",
            "torch.compile": "a Python function or module",
            "AOTInductor": "an ExportedProgram (torch.export)",
            "ONNX export": "a module or an ExportedProgram",
        },
        {
            "question": "Output",
            "torch.compile": "a faster callable, kept in memory and in a cache",
            "AOTInductor": "a .pt2 zip with a shared library and metadata",
            "ONNX export": "an .onnx file (core/36)",
        },
        {
            "question": "Graph breaks / untraceable code",
            "torch.compile": "fall back to Python",
            "AOTInductor": "not allowed: export must succeed first",
            "ONNX export": "not allowed: export must succeed first",
        },
        {
            "question": "Needs at run time",
            "torch.compile": "Python, the model's source, a C++ compiler (CPU) or Triton (GPU)",
            "AOTInductor": "torch or libtorch (C++), no compiler, no model code",
            "ONNX export": "an ONNX runtime, no torch",
        },
        {
            "question": "Portable across",
            "torch.compile": "nothing: recompiles on each machine",
            "AOTInductor": "only the platform it was built for (get_metadata() records OS, "
            "machine, CPU ISA or GPU)",
            "ONNX export": "any platform with a runtime for the opset",
        },
        {
            "question": "torch.nativert",
            # The 2.15 page has a "torch.nativert.backends" heading and nothing
            # under it; the installed package holds only private modules.
            "torch.compile": "",
            "AOTInductor": "The 2.15 torch.nativert docs page documents no Python API, so "
            "this topic does not use it.",
            "ONNX export": "",
        },
    ]
