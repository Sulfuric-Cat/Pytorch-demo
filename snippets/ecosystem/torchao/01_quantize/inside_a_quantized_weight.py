"""Inside a quantized weight

From torch-tour torchao/01, Post-training quantization with `quantize_`. Runs on its own; needs torch.

Generated from src/torch_tour/ecosystem/torchao/t01_quantize.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.metadata
import importlib.util
import logging
import os
import platform
import shutil
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cache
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
    """`optional_import` without torchao's import-time log lines.

    On import, torchao tries to load its CUDA-only extensions (MX and CUTLASS
    kernels) and logs a warning for each one a CPU machine cannot load, and
    torch warns about an enum torchao registers with torch.compile. Neither is
    an error. Only these two loggers are touched, and only during the import.
    """
    with _quiet_loggers("torchao", "torch.utils._pytree"):
        return optional_import(name)


aoq = import_quietly("torchao.quantization")


common = import_quietly("torchao.quantization.quantize_.common")


aocore = import_quietly("torchao.core.config")


aoutils = import_quietly("torchao.utils")


def sqnr_db(reference: torch.Tensor, approx: torch.Tensor) -> float:
    """Signal-to-quantization-noise ratio in dB: higher is closer.

    Each extra bit of an ideal uniform quantizer adds about 6 dB.
    """
    noise = (reference - approx).float().norm()
    if float(noise) == 0.0:
        return float("inf")
    return float(20 * torch.log10(reference.float().norm() / noise))


def cpu_configs() -> dict[str, Any]:
    """The configs of the gallery, by display name. Built on call: needs torchao."""
    return {
        "Int8WeightOnlyConfig": aoq.Int8WeightOnlyConfig(),
        "Int8DynamicActivationInt8WeightConfig": aoq.Int8DynamicActivationInt8WeightConfig(),
        "IntxWeightOnlyConfig (int8, per axis)": aoq.IntxWeightOnlyConfig(),
        "IntxWeightOnlyConfig (int4, group 32)": aoq.IntxWeightOnlyConfig(
            weight_dtype=torch.int4, granularity=aoq.PerGroup(32)
        ),
        "Int8DynamicActivationIntxWeightConfig (int4)": aoq.Int8DynamicActivationIntxWeightConfig(
            weight_dtype=torch.int4, weight_granularity=aoq.PerGroup(32)
        ),
        "Float8WeightOnlyConfig": aoq.Float8WeightOnlyConfig(),
        "Float8DynamicActivationFloat8WeightConfig": (
            aoq.Float8DynamicActivationFloat8WeightConfig()
        ),
        "Int4WeightOnlyConfig": aoq.Int4WeightOnlyConfig(group_size=32),
        "Float8DynamicActivationInt4WeightConfig": aoq.Float8DynamicActivationInt4WeightConfig(),
    }


# Configs whose weights can be shown in the next demo; all of them run on a CPU.
INSPECTABLE = (
    "Int8WeightOnlyConfig",
    "Int8DynamicActivationInt8WeightConfig",
    "IntxWeightOnlyConfig (int4, group 32)",
    "Float8WeightOnlyConfig",
)


def inside_a_quantized_weight(
    config_name: str = "Int8WeightOnlyConfig", rows: int = 8, cols: int = 64
) -> dict[str, Any]:
    """Quantize one Linear and open up the tensor subclass that replaces its weight."""
    if config_name not in INSPECTABLE:
        raise ValueError(f"choose one of {INSPECTABLE}")
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    layer = nn.Linear(cols, rows)
    with torch.no_grad():
        layer.weight.copy_(torch.randn(rows, cols, generator=generator) * 0.1)
    original = layer.weight.detach().clone()
    config = cpu_configs()[config_name]
    holder = nn.Sequential(layer)
    aoq.quantize_(holder, config)
    weight = holder[0].weight
    data_names = list(weight.tensor_data_names) + list(
        getattr(weight, "optional_tensor_data_names", None) or []
    )
    attribute_names = list(weight.tensor_attribute_names) + list(
        getattr(weight, "optional_tensor_attribute_names", None) or []
    )
    parts = {
        name: getattr(weight, name)
        for name in data_names
        if isinstance(getattr(weight, name, None), torch.Tensor)
    }
    dequantized = weight.dequantize()
    stored = sum(t.numel() * t.element_size() for t in parts.values())
    act_kwargs = getattr(weight, "act_quant_kwargs", None)
    return {
        "original": original,
        # Integer and float8 codes are shown as float so they can be drawn.
        "parts": {name: t.float() for name, t in parts.items()},
        "dequantized": dequantized.detach(),
        "error": (dequantized - original).detach(),
        "facts": {
            "isinstance(config, AOBaseConfig)": isinstance(config, aocore.AOBaseConfig),
            "type(weight)": type(weight).__name__,
            # Each config family has its own subclass: Int8Tensor for the int8
            # configs, IntxUnpackedToInt8Tensor for 1 to 8 bits, Float8Tensor.
            "is one of": [
                cls.__name__
                for cls in (aoq.Int8Tensor, aoq.IntxUnpackedToInt8Tensor, aoq.Float8Tensor)
                if isinstance(weight, cls)
            ],
            "isinstance(weight, TorchAOBaseTensor)": isinstance(weight, aoutils.TorchAOBaseTensor),
            # The subclass still claims the float dtype and shape, so code that
            # inspects weight.dtype or weight.shape keeps working.
            "weight.dtype, weight.shape": f"{weight.dtype}, {tuple(weight.shape)}",
            "tensor_data_names": data_names,
            "attributes": {name: str(getattr(weight, name, None)) for name in attribute_names},
            "bytes stored / bytes as float32": f"{stored} / {original.numel() * 4}",
            # Dynamic-activation configs keep the recipe for quantizing the
            # input on the weight itself, in a QuantizeTensorKwargs container.
            "activation recipe (act_quant_kwargs)": str(act_kwargs),
            "act_quant_kwargs is a QuantizeTensorKwargs": isinstance(
                act_kwargs, common.QuantizeTensorKwargs
            ),
            "max |dequantized - original|": float((dequantized - original).abs().max()),
            "SQNR dB": sqnr_db(original, dequantized),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(inside_a_quantized_weight())
