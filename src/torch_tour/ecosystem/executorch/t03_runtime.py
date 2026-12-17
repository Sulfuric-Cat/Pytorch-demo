"""executorch/03 · Python runtime.

The `.pte` file is meant for the C++ runtime on a device, but ExecuTorch also
ships Python bindings to that same runtime. They load a program, list its
methods and their input and output specs, and execute them, so a model can be
checked against eager PyTorch on the development machine before it ships. The
kernels that run are the C++ ones, exactly as on the device.

Docs: https://docs.pytorch.org/executorch/stable/runtime-python-api-reference.html
      https://docs.pytorch.org/executorch/stable/runtime-overview.html
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.export import Dim

from torch_tour.ecosystem.executorch.t01_export import import_quietly
from torch_tour.registry import Api, Topic, demo

exir = import_quietly("executorch.exir")
runtime = import_quietly("executorch.runtime")
xnnpack = import_quietly("executorch.backends.xnnpack.partition.xnnpack_partitioner")

_RT = "https://docs.pytorch.org/executorch/stable/runtime-python-api-reference.html"

TOPIC = Topic(
    id="executorch/03",
    title="Python runtime",
    summary=(
        "Runtime.get, loading a program from bytes or a file, verification, Program and "
        "Method, MethodMeta with the input and output specs, dynamic batch sizes within "
        "their planned bounds, latency against eager PyTorch, and loading the .pte in a "
        "fresh process."
    ),
    requires=("lib:executorch",),
    apis=(
        Api("executorch.runtime.Runtime"),
        Api("executorch.runtime.Runtime.get"),
        Api("executorch.runtime.Runtime.load_program"),
        Api("executorch.runtime.OperatorRegistry"),
        Api("executorch.runtime.OperatorRegistry.operator_names"),
        Api("executorch.runtime.Program"),
        Api("executorch.runtime.Program.method_names"),
        Api("executorch.runtime.Program.load_method"),
        Api("executorch.runtime.Program.metadata", url=_RT),
        Api("executorch.runtime.Method"),
        Api("executorch.runtime.Method.execute"),
        Api("executorch.runtime.Method.metadata"),
        Api("executorch.runtime.MethodMeta", url=_RT),
        Api("executorch.runtime.Verification", url=_RT),
    ),
    docs=(_RT, "https://docs.pytorch.org/executorch/stable/runtime-overview.html"),
)


class Classifier(nn.Module):
    def __init__(self, width: int = 32) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Linear(8, width), nn.ReLU(), nn.Linear(width, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x).softmax(-1)


def _pte(max_batch: int = 32, xnn: bool = False, width: int = 32) -> tuple[nn.Module, bytes]:
    """A classifier and its .pte bytes, exported with a dynamic batch dimension."""
    torch.manual_seed(0)
    model = Classifier(width).eval()
    # A bounded dynamic dimension: memory planning reserves room for max_batch
    # rows, and any batch up to that runs without reallocation.
    ep = torch.export.export(
        model, (torch.randn(4, 8),), dynamic_shapes=({0: Dim("batch", min=1, max=max_batch)},)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if xnn:
            edge = exir.to_edge_transform_and_lower(ep, partitioner=[xnnpack.XnnpackPartitioner()])
        else:
            edge = exir.to_edge(ep)
        return model, edge.to_executorch().buffer


def _tensor_info(info: Any) -> dict[str, Any]:
    return {
        "sizes": tuple(info.sizes()),
        "dtype": info.dtype_name() if hasattr(info, "dtype_name") else str(info.dtype()),
        "nbytes": info.nbytes(),
        "memory planned": info.is_memory_planned(),
    }


def _error(err: BaseException) -> str:
    return f"{type(err).__name__}: {str(err).strip().splitlines()[0][:200]}"


@demo("Runtime, Program, Method and MethodMeta")
def load_and_run(batch: int = 4) -> dict[str, Any]:
    """Load a .pte through the Python bindings, inspect it, run it, compare with eager."""
    model, data = _pte()
    # One Runtime per process: it owns the operator and backend registries.
    rt = runtime.Runtime.get()
    registry = rt.operator_registry
    # ignore_cleanup_errors: on Windows the runtime may keep the file mapped a
    # little longer than its Python objects live; a leftover temp file is fine.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        path = Path(folder) / "classifier.pte"
        path.write_bytes(data)
        # A path, bytes or a file object all work.
        program = rt.load_program(path, verification=runtime.Verification.InternalConsistency)
        meta = program.metadata("forward")
        method = program.load_method("forward")
        x = torch.randn(batch, 8, generator=torch.Generator().manual_seed(1))
        outputs = method.execute([x])
        facts = {
            "type(program), type(method)": f"{type(program).__name__}, {type(method).__name__}",
            "Program.method_names": sorted(program.method_names),
            # The same MethodMeta is available before loading (Program.metadata)
            # and after (Method.metadata).
            "Method.metadata.name()": method.metadata.name(),
        }
        meta_facts = method_meta_dict(meta)
        # Release the program and everything that points into it before the
        # folder is deleted: on Windows an open file cannot be removed.
        del meta, method, program
    with torch.no_grad():
        expected = model(x)
    facts |= {
        "outputs": f"list of {len(outputs)} tensor(s), shape {tuple(outputs[0].shape)}",
        "max |pte - eager|": float((outputs[0] - expected).abs().max()),
        "registered operators (OperatorRegistry.operator_names)": len(registry.operator_names),
        "is an OperatorRegistry": isinstance(registry, runtime.OperatorRegistry),
        "a few of them": sorted(registry.operator_names)[:6],
        "Verification levels": list(runtime.Verification.__members__),
    }
    return {"MethodMeta": meta_facts, "facts": facts}


def method_meta_dict(meta: Any) -> dict[str, Any]:
    """A MethodMeta as plain data."""
    return {
        "name": meta.name(),
        "num_inputs": meta.num_inputs(),
        "inputs": [_tensor_info(meta.input_tensor_meta(i)) for i in range(meta.num_inputs())],
        "num_outputs": meta.num_outputs(),
        "outputs": [_tensor_info(meta.output_tensor_meta(i)) for i in range(meta.num_outputs())],
        "num_attributes": meta.num_attributes(),
    }


@demo("Dynamic batch sizes and their bound")
def dynamic_batch(max_batch: int = 32) -> dict[str, Any]:
    """Run batches of several sizes, including one past the bound set at export."""
    model, data = _pte(max_batch=max_batch)
    method = runtime.Runtime.get().load_program(data).load_method("forward")
    results = {}
    for batch in (1, max_batch // 2, max_batch, max_batch + 1):
        x = torch.randn(batch, 8)
        try:
            out = method.execute([x])[0]
            with torch.no_grad():
                results[f"batch {batch}"] = (
                    f"ok, {tuple(out.shape)}, max diff {float((out - model(x)).abs().max()):.1e}"
                )
        except RuntimeError as err:
            # The input buffer was planned for max_batch rows; the runtime
            # refuses to grow it instead of allocating behind your back.
            results[f"batch {batch}"] = _error(err)
    return {
        "calls": results,
        # MethodMeta reports the planned (upper-bound) sizes.
        "planned input": _tensor_info(method.metadata.input_tensor_meta(0)),
    }


@demo("Damaged files are rejected")
def verification() -> dict[str, str]:
    """Load a truncated and a corrupted .pte and read the errors."""
    _, data = _pte()
    rt = runtime.Runtime.get()
    # Flip every bit of one byte inside the flatbuffer, past the header.
    corrupted = bytearray(data)
    corrupted[200] ^= 0xFF
    cases = {
        "intact, Verification.Minimal": data,
        "truncated to 100 bytes": data[:100],
        "one byte flipped, InternalConsistency": bytes(corrupted),
    }
    results = {}
    for name, blob in cases.items():
        # Minimal checks only the header; InternalConsistency also walks the
        # flatbuffer's offsets, which costs time on large files.
        level = (
            runtime.Verification.Minimal
            if "Minimal" in name
            else runtime.Verification.InternalConsistency
        )
        try:
            rt.load_program(blob, verification=level).load_method("forward")
            results[name] = "loaded"
        except RuntimeError as err:
            results[name] = _error(err)
    return results


@demo("Latency: eager against the .pte", slow=True, fast={"repeats": 2, "batches": (1, 8)})
def latency(
    repeats: int = 30, batches: tuple[int, ...] = (1, 8, 32, 128), width: int = 1024
) -> dict[str, Any]:
    """Median time per call for eager PyTorch, a portable .pte and an XNNPACK .pte.

    A wide hidden layer makes the matmuls, not the call overhead, dominate.
    """
    model, portable = _pte(max_batch=max(batches), width=width)
    _, delegated = _pte(max_batch=max(batches), xnn=True, width=width)
    rt = runtime.Runtime.get()
    methods = {
        "portable .pte": rt.load_program(portable).load_method("forward"),
        "XNNPACK .pte": rt.load_program(delegated).load_method("forward"),
    }

    def median_ms(fn: Any) -> float:
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            fn()
            times.append(time.perf_counter() - start)
        times.sort()
        return times[len(times) // 2] * 1e3

    curves: dict[str, list[float]] = {"eager PyTorch": [], **{name: [] for name in methods}}
    for batch in batches:
        x = torch.randn(batch, 8)
        with torch.no_grad():
            curves["eager PyTorch"].append(median_ms(lambda x=x: model(x)))
        for name, method in methods.items():
            curves[name].append(median_ms(lambda m=method, x=x: m.execute([x])))
    # Reported only: on a busy shared machine the numbers move between runs.
    return {"batches": list(batches), "median ms": curves}


# Runs in a separate interpreter: a script string rather than a function, so
# it works the same with spawn (Windows, macOS) and fork (Linux).
_CHILD = """
import json, sys
import torch
from executorch.runtime import Runtime
program = Runtime.get().load_program(sys.argv[1])
x = torch.arange(16, dtype=torch.float32).reshape(2, 8) / 16
out = program.load_method("forward").execute([x])[0]
print(json.dumps({"methods": sorted(program.method_names), "output": out.tolist()}))
"""


@demo("Loading the .pte in a fresh process", slow=True)
def fresh_process(timeout: float = 120.0) -> dict[str, Any]:
    """Run the saved program in a new Python process that never saw the model class.

    The child imports only torch and executorch.runtime: everything it needs
    is in the file, which is the point of the format.
    """
    model, data = _pte()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "classifier.pte"
        path.write_bytes(data)
        start = time.perf_counter()
        done = subprocess.run(
            [sys.executable, "-c", _CHILD, str(path)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        seconds = time.perf_counter() - start
    if done.returncode != 0:
        tail = done.stderr.strip().splitlines()[-1:] or [""]
        return {"returncode": done.returncode, "error": tail[0]}
    # The child may log to stdout before the JSON line; the last line is ours.
    child = json.loads(done.stdout.strip().splitlines()[-1])
    x = torch.arange(16, dtype=torch.float32).reshape(2, 8) / 16
    with torch.no_grad():
        expected = model(x)
    return {
        "returncode": done.returncode,
        "methods in the child": child["methods"],
        "max |child - eager|": float((torch.tensor(child["output"]) - expected).abs().max()),
        "child process seconds (mostly imports)": round(seconds, 2),
    }
