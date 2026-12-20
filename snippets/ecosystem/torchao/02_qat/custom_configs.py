"""Custom fake-quantize configs, embeddings and learnable scales

From torch-tour torchao/02, Quantization-aware training. Runs on its own; needs torch.

Generated from src/torch_tour/ecosystem/torchao/t02_qat.py by tools/snippets.py. Edit that file, not this one.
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


qat = import_quietly("torchao.quantization.qat")


def _first_line(err: BaseException, width: int = 150) -> str:
    text = str(err).strip().splitlines()
    return f"{type(err).__name__}: {text[0][:width] if text else ''}"


def _modules(model: nn.Module) -> list[dict[str, str]]:
    rows = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear | nn.Embedding):
            weight = module.weight
            rows.append(
                {
                    "module": name,
                    "class": type(module).__name__,
                    "weight": type(weight).__name__,
                    "weight fake quantizer": str(
                        getattr(getattr(module, "weight_fake_quantizer", None), "config", "")
                    )[:90],
                    "activation fake quantizer": str(
                        getattr(getattr(module, "activation_fake_quantizer", None), "config", "")
                    )[:90],
                }
            )
    return rows


class _Bag(nn.Module):
    """An embedding bag and two Linears: something with both kinds of weights."""

    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(50, 32)
        self.fc = nn.Linear(32, 32)
        self.out = nn.Linear(32, 4)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.out(torch.relu(self.fc(self.emb(tokens).mean(1))))


def custom_configs() -> dict[str, Any]:
    """QATConfig built from fake-quantize configs instead of a PTQ config.

    Useful for experiments with schemes that have no PTQ config yet. The price:
    without a base config, convert has nothing to convert to.
    """
    torch.manual_seed(0)
    tokens = torch.randint(0, 50, (8, 5))

    # Activations: int8, one scale per token (row), asymmetric because ReLU
    # outputs are not centred on zero. Weights: int4 in groups of 16.
    act = qat.IntxFakeQuantizeConfig(torch.int8, "per_token", is_symmetric=False)
    weight = qat.IntxFakeQuantizeConfig(torch.int4, group_size=16, is_symmetric=True)
    model = _Bag()
    aoq.quantize_(model, qat.QATConfig(activation_config=act, weight_config=weight, step="prepare"))
    linears = _modules(model)

    # Embeddings are lookups, not matmuls: only their weight is fake-quantized,
    # and quantize_ needs a filter that selects them.
    aoq.quantize_(
        model,
        qat.QATConfig(weight_config=weight, step="prepare"),
        filter_fn=lambda module, fqn: isinstance(module, nn.Embedding),
    )
    with_embedding = _modules(model)
    is_fake_embedding = isinstance(model.emb, qat.FakeQuantizedEmbedding)
    is_fake_linear = isinstance(model.fc, qat.FakeQuantizedLinear)
    out = model.emb.forward(tokens)

    try:
        aoq.quantize_(
            model, qat.QATConfig(activation_config=act, weight_config=weight, step="convert")
        )
        convert = "converted"
    except ValueError as err:
        convert = _first_line(err)

    # Float8 fake quantization for activations and weights.
    f8_model = _Bag()
    f8 = qat.Float8FakeQuantizeConfig()
    aoq.quantize_(f8_model, qat.QATConfig(activation_config=f8, weight_config=f8, step="prepare"))

    # Learnable scales: with is_dynamic=False and range_learning=True the scale
    # becomes an nn.Parameter that the optimizer trains. It must be initialised
    # from real data before training, which initialize_fake_quantizers does.
    learned = _Bag()
    learnable = qat.IntxFakeQuantizeConfig(
        torch.int4, group_size=16, is_symmetric=True, is_dynamic=False, range_learning=True
    )
    aoq.quantize_(learned, qat.QATConfig(weight_config=learnable, step="prepare"))
    scale_before = learned.fc.weight_fake_quantizer.scale
    qat.initialize_fake_quantizers(learned, (tokens,))
    scale = learned.fc.weight_fake_quantizer.scale
    return {
        "Linears after prepare": linears,
        "after preparing the embedding too": with_embedding,
        "Float8FakeQuantizeConfig": _modules(f8_model),
        "facts": {
            "model.emb is a FakeQuantizedEmbedding": is_fake_embedding,
            "model.fc is a FakeQuantizedLinear": is_fake_linear,
            "embedding output": str(tuple(out.shape)),
            "convert without a base config": convert,
            "scale before initialize_fake_quantizers": str(scale_before),
            "scale after": f"{type(scale).__name__} {tuple(scale.shape)}",
            "scale requires_grad": scale.requires_grad,
            "learnable scales among the parameters": [
                name for name, _ in learned.named_parameters() if name.endswith("scale")
            ],
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(custom_configs())
