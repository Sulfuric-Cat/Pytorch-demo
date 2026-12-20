"""Quantized inference: quantize_inference_model and shard_quant_model

From torch-tour torchrec/05, Sharding, distributed training and inference. Runs on its own; needs torch.

Generated from src/torch_tour/ecosystem/torchrec/t05_distributed.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import copy
import importlib
import importlib.metadata
import importlib.util
import logging
import os
import platform
import shutil
import sys
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cache
from types import ModuleType
from typing import Any

import torch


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


class _DropAll(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return False


@contextlib.contextmanager
def quiet_torchrec_logs(*loggers: str) -> Iterator[None]:
    """Silence the two harmless warnings torchrec prints on first use, then undo.

    Importing fbgemm-gpu logs a "compat table has no entry" warning on the
    *root* logger with `logging.warning`, which would also call
    `logging.basicConfig()` and so install a handler on the root logger for
    the whole process. A temporary NullHandler prevents that, a temporary
    filter drops the message, and both are removed afterwards so that logging
    for other code is left exactly as it was. The first JaggedTensor ever built
    also logs a one-off torch.fx note; it is filtered the same way. Some
    torchrec.metrics modules import torchmetrics, whose import raises a
    DeprecationWarning about distutils; `catch_warnings` restores the filters.
    Names in `loggers` are silenced too, for the duration of the block only.
    """
    root = logging.getLogger()
    named = [logging.getLogger(name) for name in ("torch.fx._symbolic_trace", *loggers)]
    drop, guard = _DropAll(), logging.NullHandler()
    root.addHandler(guard)
    root.addFilter(drop)
    for log in named:
        log.addFilter(drop)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            yield
    finally:
        for log in named:
            log.removeFilter(drop)
        root.removeFilter(drop)
        root.removeHandler(guard)


def import_torchrec(name: str = "torchrec") -> Any:
    """`optional_import` of a torchrec module with its import-time warnings silenced."""
    with quiet_torchrec_logs():
        module = optional_import(name)
        if module and name == "torchrec.sparse.jagged_tensor":
            # Spend the once-per-process torch.fx note while the filter is on.
            module.JaggedTensor(values=torch.zeros(0), lengths=torch.zeros(0, dtype=torch.int32))
    return module


jagged = import_torchrec("torchrec.sparse.jagged_tensor")


configs = import_torchrec("torchrec.modules.embedding_configs")


modules = import_torchrec("torchrec.modules.embedding_modules")


global_settings = import_torchrec("torchrec.distributed.global_settings")


inference = import_torchrec("torchrec.inference.modules")


_PLANNER_TYPES_LOG = "torchrec.distributed.planner.types"


class _Lookup(torch.nn.Module):
    """A model whose only work is the embedding lookup, to keep the focus there."""

    def __init__(self, dim: int, rows: int) -> None:
        super().__init__()
        self.ebc = modules.EmbeddingBagCollection(
            tables=[
                configs.EmbeddingBagConfig(
                    name=f"t{i}", embedding_dim=dim, num_embeddings=rows, feature_names=[f"f{i}"]
                )
                for i in range(3)
            ]
        )

    def forward(self, features: Any) -> Any:
        return self.ebc(features)


QUANT_DTYPES = {"int8": "qint8", "int4": "quint4x2", "fp16": "float16"}


def quantized_inference(
    dtype: str = "int8", dim: int = 64, rows: int = 1000, world_size: int = 2, seed: int = 0
) -> dict[str, Any]:
    """Shrink the tables for serving, then shard the quantized model.

    quantize_inference_model swaps every EmbeddingBagCollection for a
    quantized one backed by FBGEMM's inference kernels. Each int8 or int4 row
    is stored as [fp16 scale | fp16 bias | codes] padded to a multiple of 16
    bytes, and value = code * scale + bias; fp16 rows are just halves.

    shard_quant_model then places the tables on `world_size` devices (here
    CPU "devices" of one process: inference sharding needs no process group).
    On CPU both steps, and the sharded forward, need
    `set_propogate_device(True)` (spelled like that in torchrec); without it
    the kernels are created for CUDA. It is a global switch, so this demo
    restores it afterwards.
    """
    torch.manual_seed(seed)
    model = _Lookup(dim, rows)
    g = torch.Generator().manual_seed(seed)
    kjt = jagged.KeyedJaggedTensor.from_lengths_sync(
        keys=["f0", "f1", "f2"],
        values=torch.randint(0, rows, (24,), generator=g),
        lengths=torch.full((12,), 2, dtype=torch.int32),
    )
    with torch.no_grad():
        reference = model(kjt)
    # Without this switch the inference kernels are created for torch.cuda.
    before = global_settings.get_propogate_device()
    global_settings.set_propogate_device(True)
    # FBGEMM's inference kernels log through the root logger (which would
    # configure logging for the whole process) and shard_quant_model builds
    # its Topology directly (which logs a warning); both are muted here only.
    try:
        with quiet_torchrec_logs(_PLANNER_TYPES_LOG):
            quant = inference.quantize_inference_model(
                copy.deepcopy(model), quantization_dtype=getattr(torch, QUANT_DTYPES[dtype])
            )
            with torch.no_grad():
                quantized = quant(kjt)
            sharded, plan = inference.shard_quant_model(
                copy.deepcopy(quant),
                world_size=world_size,
                compute_device="cpu",
                sharding_device="cpu",
            )
            # Sharding builds new kernels, so the weights are loaded afterwards,
            # as a serving system would from a checkpoint. The quantized kernel
            # hands out each table as (codes, scale and bias); the sharded
            # module's state_dict names them weight, weight_qscale, weight_qbias.
            tables = quant.ebc.tbes[0].split_embedding_weights()
            weights = {}
            for i, (codes, qparams) in enumerate(tables):
                prefix = f"ebc.embedding_bags.t{i}.weight"
                weights[prefix] = codes
                if qparams is not None:
                    weights[prefix + "_qscale"] = qparams[:, 0:2].contiguous().view(torch.float16)
                    weights[prefix + "_qbias"] = qparams[:, 2:4].contiguous().view(torch.float16)
            if dtype != "int4":
                # The sharded int4 state_dict wraps codes in torchrec's packed
                # UInt4Tensor, which a plain uint8 tensor cannot be copied into.
                sharded.load_state_dict(weights, strict=False)
            # The switch is read again in forward, so the call stays inside.
            with torch.no_grad():
                sharded_out = sharded(kjt)
    finally:
        global_settings.set_propogate_device(before)
    codes, qparams = quant.ebc.tbes[0].split_embedding_weights()[0]
    row_bytes = codes.shape[1] + (qparams.shape[1] if qparams is not None else 0)
    align = quant.ebc.tbes[0].row_alignment
    stored = -(-row_bytes // align) * align
    facts: dict[str, Any] = {
        "module after quantization": f"{type(quant.ebc).__module__}.{type(quant.ebc).__name__}",
        "fp32 row (bytes)": dim * 4,
        "codes per row (bytes)": codes.shape[1],
        "scale + bias per row (bytes)": qparams.shape[1] if qparams is not None else 0,
        f"stored row, padded to {align} bytes": stored,
        "size vs fp32": round(stored / (dim * 4), 3),
        "max |quantized - float| over outputs": round(
            float((quantized.values() - reference.values()).abs().max()), 6
        ),
    }
    layout = {"fp16 scale": 2, "fp16 bias": 2} if qparams is not None else {}
    layout[f"{dtype} codes"] = codes.shape[1]
    layout["padding"] = stored - row_bytes
    if qparams is not None:
        # Decode one table by hand: value = code * scale + bias, per row.
        # int4 packs two codes per byte, low nibble first.
        if dtype == "int4":
            values = torch.stack([codes & 0xF, codes >> 4], dim=-1).flatten(1).float()
        else:
            values = codes.float()
        scale_bias = qparams[:, :4].contiguous().view(torch.float16).float()
        decoded = values * scale_bias[:, :1] + scale_bias[:, 1:]
        weight = model.ebc.embedding_bags["t0"].weight.detach()
        facts["decode code * scale + bias: max error"] = round(
            float((decoded - weight).abs().max()), 6
        )
    facts.update(
        {
            "sharded module": type(sharded.ebc).__name__,
            "plan": {k: (v.sharding_type, v.ranks) for k, v in plan.plan["ebc"].items()},
            "sharded output keys (grouped by rank)": sharded_out.keys(),
            "unsharded output keys": quantized.keys(),
            # KeyedTensor.keys() is a method returning a list, not dict keys.
            "sharded == quantized, per key": (
                all(torch.equal(sharded_out[k], quantized[k]) for k in quantized.keys())  # noqa: SIM118
                if dtype != "int4"
                else "not compared: int4 weights were not reloaded"
            ),
            "propagate-device switch restored": global_settings.get_propogate_device() == before,
        }
    )
    return {"layout": layout, "facts": facts}


if __name__ == "__main__":
    from pprint import pprint

    pprint(quantized_inference())
