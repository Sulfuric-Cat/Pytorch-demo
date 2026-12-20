"""ETDump and the Inspector: where the time goes

From torch-tour executorch/05, Developer tools. Runs on its own; needs torch.

Generated from src/torch_tour/ecosystem/executorch/t05_devtools.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.metadata
import importlib.util
import io
import logging
import os
import platform
import shutil
import sys
import tempfile
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from torch import nn


class Unavailable(RuntimeError):
    """A feature cannot run on this machine. `reason` says why, `fix` how to enable it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(reason if not fix else f"{reason} {fix}")
        self.reason = reason
        self.fix = fix


@dataclass(frozen=True)
class Capability:
    name: str
    ok: bool
    reason: str = ""  # why it is missing (empty when ok)
    fix: str = ""  # what the reader can do about it
    detail: str = ""  # what was found (version, path, device name)


_PROBES: dict[str, Callable[[], Capability]] = {}


def probe(name: str) -> Callable[[Callable[[], Capability]], Callable[[], Capability]]:
    def register(fn: Callable[[], Capability]) -> Callable[[], Capability]:
        _PROBES[name] = fn
        return fn

    return register


@cache
def capability(name: str) -> Capability:
    """Look up one capability. Results are cached: probes can be slow (compiling)."""
    if name.startswith("lib:"):
        return _library(name[4:])
    if name not in _PROBES:
        raise KeyError(f"unknown capability {name!r}; known: {sorted(_PROBES)}")
    return _PROBES[name]()


@probe("accelerator")
def _accelerator() -> Capability:
    if torch.accelerator.is_available():
        acc = torch.accelerator.current_accelerator()
        return Capability("accelerator", True, detail=str(acc))
    return Capability(
        "accelerator",
        False,
        "No accelerator (CUDA, MPS or XPU) is available, so this runs on CPU only.",
        "Install the 'cuda' extra on a machine with an NVIDIA GPU.",
    )


@probe("cuda")
def _cuda() -> Capability:
    if torch.cuda.is_available():
        return Capability("cuda", True, detail=torch.cuda.get_device_name(0))
    built = torch.backends.cuda.is_built()
    return Capability(
        "cuda",
        False,
        "CUDA is not available: "
        + ("no NVIDIA GPU or driver was found." if built else "this is a CPU-only build of torch."),
        "Run `uv sync --extra cuda` on a machine with an NVIDIA GPU.",
    )


@probe("multi_gpu")
def _multi_gpu() -> Capability:
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if count >= 2:
        return Capability("multi_gpu", True, detail=f"{count} GPUs")
    return Capability("multi_gpu", False, f"This needs two or more GPUs; found {count}.")


@probe("mps")
def _mps() -> Capability:
    if torch.backends.mps.is_available():
        return Capability("mps", True)
    return Capability("mps", False, "MPS needs Apple silicon and macOS 15 or newer.")


@probe("xpu")
def _xpu() -> Capability:
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return Capability("xpu", True)
    return Capability("xpu", False, "XPU needs an Intel GPU and the xpu build of torch.")


@probe("linux")
def _linux() -> Capability:
    if sys.platform == "linux":
        return Capability("linux", True)
    return Capability(
        "linux", False, f"This feature is Linux only; this machine runs {platform.system()}."
    )


@probe("not_windows")
def _not_windows() -> Capability:
    if sys.platform != "win32":
        return Capability("not_windows", True)
    return Capability("not_windows", False, "This feature is not supported on native Windows.")


@probe("compiler")
def _compiler() -> Capability:
    """A C++ compiler on PATH. torch.compile's CPU backend, AOTInductor and
    cpp_extension all shell out to one."""
    # On Windows torch wants MSVC's cl.exe, which is only on PATH inside a
    # "Developer PowerShell" or after running vcvars64.bat. clang-cl alone does
    # not count: cpp_extension looks for cl specifically (`where cl`).
    candidates = ["cl"] if sys.platform == "win32" else ["g++", "clang++", "c++"]
    override = os.environ.get("CXX")
    if override:
        candidates.insert(0, override)
    for name in candidates:
        path = shutil.which(name)
        if path:
            return Capability("compiler", True, detail=path)
    fix = (
        "Install Visual Studio Build Tools (C++ workload) and start from a "
        "Developer PowerShell so that cl.exe is on PATH."
        if sys.platform == "win32"
        else "Install g++ or clang++ (for example `sudo apt install g++`)."
    )
    return Capability("compiler", False, "No C++ compiler was found on PATH.", fix)


@probe("inductor")
def _inductor() -> Capability:
    """Can torch.compile's default backend really build and run code here?

    Finding a compiler is not enough (headers, the MSVC language pack and Triton
    can all be missing), so this compiles one tiny function and checks the result.
    """
    compiler = capability("compiler")
    if not compiler.ok:
        return Capability("inductor", False, compiler.reason, compiler.fix)
    try:
        compiled = torch.compile(lambda x: torch.sin(x) + 1)
        out = compiled(torch.zeros(4))
        if not torch.allclose(out, torch.ones(4)):
            raise RuntimeError("compiled function returned a wrong result")
    except Exception as err:  # any failure means "skip", not "crash"
        first_line = str(err).strip().splitlines()[0] if str(err).strip() else type(err).__name__
        return Capability(
            "inductor",
            False,
            f"torch.compile's inductor backend failed here: {first_line[:200]}",
            "The eager and aot_eager backends still work and are used instead.",
        )
    finally:
        torch.compiler.reset()
    return Capability("inductor", True, detail=compiler.detail)


@probe("triton")
def _triton() -> Capability:
    if importlib.util.find_spec("triton") is None:
        return Capability(
            "triton",
            False,
            "Triton is not installed. It ships for Linux only, so compiled GPU "
            "kernels are not available on native Windows or macOS.",
        )
    cuda = capability("cuda")
    if not cuda.ok:
        return Capability("triton", False, "Triton is installed but needs a GPU. " + cuda.reason)
    return Capability("triton", True)


@probe("ffmpeg")
def _ffmpeg() -> Capability:
    """FFmpeg for torchcodec's video and audio decoders.

    torchcodec loads FFmpeg's shared libraries, so the reliable test is to make
    torchcodec decode something; the `ffmpeg` executable is only a hint.
    """
    lib = capability("lib:torchcodec")
    if not lib.ok:
        return Capability("ffmpeg", False, lib.reason, lib.fix)
    fix = (
        "Install a 'shared' FFmpeg build (versions 4 to 9) and put its bin folder on PATH; "
        "on Windows: `winget install Gyan.FFmpeg.Shared`."
        if sys.platform == "win32"
        else "Install FFmpeg (for example `sudo apt install ffmpeg`)."
    )
    try:
        from torchcodec.decoders import AudioDecoder
        from torchcodec.encoders import AudioEncoder

        wav = AudioEncoder(torch.zeros(1, 800), sample_rate=8000).to_tensor(format="wav")
        AudioDecoder(wav).get_all_samples()
    except Exception as err:
        first_line = str(err).strip().splitlines()[0] if str(err).strip() else type(err).__name__
        return Capability(
            "ffmpeg", False, f"torchcodec could not load FFmpeg: {first_line[:200]}", fix
        )
    return Capability("ffmpeg", True, detail=shutil.which("ffmpeg") or "shared libraries found")


@probe("gloo")
def _gloo() -> Capability:
    if torch.distributed.is_available() and torch.distributed.is_gloo_available():
        return Capability("gloo", True)
    return Capability(
        "gloo", False, "This build of torch has no gloo backend for torch.distributed."
    )


@probe("nccl")
def _nccl() -> Capability:
    if (
        torch.distributed.is_available()
        and torch.distributed.is_nccl_available()
        and torch.cuda.is_available()
    ):
        return Capability("nccl", True)
    why = (
        "NCCL is not built for Windows."
        if sys.platform == "win32"
        else "NCCL needs a CUDA build of torch and at least one NVIDIA GPU."
    )
    return Capability("nccl", False, why, "The gloo backend is used instead where possible.")


@probe("rpc")
def _rpc() -> Capability:
    try:
        from torch.distributed import rpc

        if rpc.is_available():
            return Capability("rpc", True)
    except Exception:
        pass
    return Capability(
        "rpc",
        False,
        "torch.distributed.rpc is not available in this build (it is not built for Windows).",
    )


@probe("valgrind")
def _valgrind() -> Capability:
    if sys.platform == "linux" and shutil.which("valgrind"):
        return Capability("valgrind", True)
    return Capability(
        "valgrind", False, "Callgrind instruction counts need Linux with valgrind installed."
    )


# import name -> (extra to install, note shown when it cannot be installed here)
_EXTRAS: dict[str, tuple[str, str]] = {
    "torchvision": ("vision", ""),
    "torchaudio": ("audio", ""),
    "torchcodec": ("codec", ""),
    "torchdata": ("data", ""),
    "torchao": ("ao", ""),
    "tensordict": ("tensordict", ""),
    "torchrl": ("rl", ""),
    "torchrec": ("rec", "torchrec depends on fbgemm-gpu, which only ships Linux wheels."),
    "executorch": ("executorch", ""),
    "captum": ("captum", ""),
    "opacus": ("opacus", ""),
    "sklearn": ("captum", ""),
    "hydra": ("rl", ""),
    "onnx": ("onnx", ""),
    "onnxscript": ("onnx", ""),
    "onnxruntime": ("onnx", ""),
}


def _library(name: str) -> Capability:
    root = name.split(".")[0]
    extra, note = _EXTRAS.get(root, ("", ""))
    try:
        found = importlib.util.find_spec(root) is not None
    except (ImportError, ValueError):
        found = False
    if found:
        return Capability(f"lib:{name}", True)
    if note and sys.platform != "linux":
        return Capability(f"lib:{name}", False, f"{root} is not available on this platform. {note}")
    fix = (
        f"Install it with `uv sync --extra {extra}` (keep your cpu or cuda extra)."
        if extra
        else f"Install {root}."
    )
    return Capability(f"lib:{name}", False, f"The optional library {root} is not installed.", fix)


class _Missing:
    """Stands in for an optional module that is not installed.

    Topic modules import their library at the top like any other code. When the
    library is absent, attribute access raises `Unavailable` instead of the module
    import raising ImportError, so the topic can still be listed and explained.
    """

    def __init__(self, cap: Capability) -> None:
        object.__setattr__(self, "_cap", cap)

    def __getattr__(self, attr: str) -> Any:
        cap: Capability = object.__getattribute__(self, "_cap")
        raise Unavailable(cap.reason, cap.fix)

    def __bool__(self) -> bool:
        return False


def optional_import(name: str) -> ModuleType:
    """Import an optional library, or return a placeholder that explains itself on use."""
    cap = capability(f"lib:{name}")
    if not cap.ok:
        return _Missing(cap)  # type: ignore[return-value]
    try:
        return importlib.import_module(name)
    except Exception as err:  # installed but broken (ABI mismatch, missing system library)
        first_line = str(err).strip().splitlines()[0] if str(err).strip() else type(err).__name__
        return _Missing(
            Capability(
                f"lib:{name}",
                False,
                f"{name} is installed but failed to import: {first_line[:200]}",
            )
        )  # type: ignore[return-value]


@contextlib.contextmanager
def _quiet_loggers(*names: str) -> Iterator[None]:
    """Raise some loggers to ERROR for the duration of a block, then restore them."""
    loggers = [logging.getLogger(name) for name in names]
    levels = [logger.level for logger in loggers]
    for logger in loggers:
        logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        for logger, level in zip(loggers, levels, strict=True):
            logger.setLevel(level)


def import_quietly(name: str) -> Any:
    """`optional_import` without the log lines torchao prints when ExecuTorch imports it.

    ExecuTorch's quantization support imports torchao, which tries to load its
    CUDA-only extensions and logs a warning for each one a CPU machine cannot
    load. Only those loggers are touched, and only during the import.
    """
    with _quiet_loggers("torchao", "torch.utils._pytree"):
        return optional_import(name)


exir = import_quietly("executorch.exir")


runtime = import_quietly("executorch.runtime")


devtools = import_quietly("executorch.devtools")


inspector_module = import_quietly("executorch.devtools.inspector")


xnnpack = import_quietly("executorch.backends.xnnpack.partition.xnnpack_partitioner")


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 8, 3, padding=1)
        self.fc = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.conv(x)).mean((2, 3))
        return torch.softmax(self.fc(h), -1)


def _example() -> tuple[nn.Module, torch.Tensor]:
    torch.manual_seed(0)
    return Net().eval(), torch.randn(2, 1, 12, 12)


def _build(xnn: bool, x: torch.Tensor, model: nn.Module) -> Any:
    """An ExecutorchProgramManager whose ETRecord was recorded along the way."""
    ep = torch.export.export(model, (x,))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if xnn:
            edge = exir.to_edge_transform_and_lower(
                ep, partitioner=[xnnpack.XnnpackPartitioner()], generate_etrecord=True
            )
        else:
            edge = exir.to_edge(ep, generate_etrecord=True)
        return edge.to_executorch()


def _profile(xnn: bool, runs: int, debug: bool) -> tuple[Any, Any]:
    """Run a program with ETDump on and return an Inspector plus the ETRecord."""
    model, x = _example()
    manager = _build(xnn, x, model)
    record = manager.get_etrecord()
    record.update_representative_inputs([(x,)])
    folder = tempfile.mkdtemp()
    etdump = Path(folder) / "run.etdp"
    debug_file = Path(folder) / "debug.bin"
    # enable_etdump makes the runtime record events; a debug buffer also
    # captures intermediate outputs (needed for the numeric gap).
    program = runtime.Runtime.get().load_program(
        manager.buffer, enable_etdump=True, debug_buffer_size=(1 << 20) if debug else 0
    )
    method = program.load_method("forward")
    for _ in range(runs):
        method.execute([x])
    program.write_etdump_result_to_file(str(etdump), str(debug_file))
    if not etdump.exists():
        # The call returns without error but writes nothing when the runtime
        # was built without event tracing (seen with the Windows wheel).
        raise Unavailable(
            "This executorch runtime wrote no ETDump file, so it records no events here.",
            "The Linux wheel includes it.",
        )
    record_path = Path(folder) / "etrecord.bin"
    record.save(str(record_path))
    with warnings.catch_warnings():
        # The inspector wraps read-only buffers in tensors and warns about it.
        warnings.simplefilter("ignore")
        inspector = devtools.Inspector(
            etdump_path=str(etdump),
            etrecord=str(record_path),
            debug_buffer_path=str(debug_file) if debug else None,
            # Attach to each event the module path it came from (conv, fc).
            enable_module_hierarchy=True,
        )
    return inspector, folder


def profile(runs: int = 5, delegated: bool = False) -> dict[str, Any]:
    """Profile a few runs in the Python runtime and read the events back."""
    inspector, folder = _profile(delegated, runs, debug=False)
    try:
        with warnings.catch_warnings():
            # pandas warns about a deprecated argument inside the Inspector.
            warnings.simplefilter("ignore")
            frame = inspector.to_dataframe()
        rows = [
            {
                "block": r["event_block_name"],
                "event": r["event_name"],
                "avg ms": float(r["avg (ms)"]),
                "p90 ms": float(r["p90 (ms)"]),
                "runs": len(r["raw"]),
                "delegated": bool(r["is_delegated_op"]),
                "backend": r["delegate_backend_name"] or "",
                "op_types": ", ".join(r["op_types"]),
            }
            for _, r in frame.iterrows()
        ]
        # Event blocks group events: one for loading, one per execute() call
        # (merged across runs, with the raw timings kept per run).
        blocks = inspector.event_blocks
        block_types = {type(b).__name__ for b in blocks}
        first_event = next(e for b in blocks for e in b.events if b.name == "Execute")
        timeline = []
        for block in blocks:
            if block.name != "Execute":
                continue
            for event in block.events:
                # OPERATOR_CALL wraps each native_call_* event (same span plus
                # dispatch overhead), and Method::execute spans everything.
                if event.perf_data is None or event.name in ("Method::execute", "OPERATOR_CALL"):
                    continue
                for run, (start, duration) in enumerate(
                    zip(event.start_time or [], event.perf_data.raw, strict=False)
                ):
                    timeline.append(
                        {"event": event.name, "run": run, "start": start, "ms": duration}
                    )
        tabular = io.StringIO()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            inspector.print_data_tabular(file=tabular)
        # Sums the average time of the events whose module path matches. The
        # docstring says seconds; the values are in the Inspector's target
        # time scale, milliseconds by default.
        per_module = {name: inspector.find_total_for_module(name) for name in ("conv", "fc")}
    finally:
        for path in Path(folder).iterdir():
            path.unlink()
        Path(folder).rmdir()
    return {
        "rows": rows,
        "timeline": timeline,
        "facts": {
            "event block types": sorted(block_types),
            "is an EventBlock": isinstance(blocks[0], inspector_module.EventBlock),
            "is an Event": isinstance(first_event, inspector_module.Event),
            "event blocks": [b.name for b in blocks],
            "an Event's fields": {
                "name": first_event.name,
                "op_types": first_event.op_types,
                "debug_handles": str(first_event.debug_handles),
                "is_delegated_op": first_event.is_delegated_op,
                "perf_data.avg (ms)": round(float(first_event.perf_data.avg), 4),
            },
            "graph the Inspector maps events to": type(inspector.get_exported_program()).__name__,
            "find_total_for_module (ms)": per_module,
        },
        "print_data_tabular": tabular.getvalue(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(profile())
