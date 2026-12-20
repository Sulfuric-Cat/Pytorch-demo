"""prepare, fake-quantized training, convert

From torch-tour torchao/02, Quantization-aware training. Runs on its own; needs torch.

Generated from src/torch_tour/ecosystem/torchao/t02_qat.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import functools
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


def _generator(seed: int) -> torch.Generator:
    # A private Generator keeps the global RNG untouched, so calling a data
    # helper never changes the random numbers of the demo that called it.
    return torch.Generator().manual_seed(seed)


# Which of the seven segments each digit lights, in the order
# top, top-right, bottom-right, bottom, bottom-left, top-left, middle.
_SEGMENTS = (
    (1, 1, 1, 1, 1, 1, 0),
    (0, 1, 1, 0, 0, 0, 0),
    (1, 1, 0, 1, 1, 0, 1),
    (1, 1, 1, 1, 0, 0, 1),
    (0, 1, 1, 0, 0, 1, 1),
    (1, 0, 1, 1, 0, 1, 1),
    (1, 0, 1, 1, 1, 1, 1),
    (1, 1, 1, 0, 0, 0, 0),
    (1, 1, 1, 1, 1, 1, 1),
    (1, 1, 1, 1, 0, 1, 1),
)


def segment_digits(
    n: int = 512, size: int = 16, noise: float = 0.2, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Grayscale seven-segment digits 0 to 9, shape (n, 1, size, size), labels (n,).

    An offline stand-in for MNIST with ten classes. Each digit gets a random
    position, width and height, so a network has to recognise the arrangement
    of strokes rather than memorise pixels; some digits differ by one segment
    (8 and 0, 8 and 9, 7 and 1), which gives a confusion matrix something to show.
    """
    if size < 12:
        raise ValueError("size must be at least 12 to fit a digit")
    g = _generator(seed)
    images = torch.zeros(n, 1, size, size)
    labels = torch.randint(0, 10, (n,), generator=g)
    for i, label in enumerate(labels.tolist()):
        width = int(torch.randint(5, size // 2 + 1, (1,), generator=g))
        height = int(torch.randint(size // 2 + 2, size - 2, (1,), generator=g))
        top = int(torch.randint(1, size - height, (1,), generator=g))
        left = int(torch.randint(1, size - width, (1,), generator=g))
        bottom, right, middle = top + height - 1, left + width - 1, top + (height - 1) // 2
        top_on, tr, br, bottom_on, bl, tl, middle_on = _SEGMENTS[label]
        canvas = images[i, 0]
        if top_on:
            canvas[top, left : right + 1] = 1.0
        if middle_on:
            canvas[middle, left : right + 1] = 1.0
        if bottom_on:
            canvas[bottom, left : right + 1] = 1.0
        if tl:
            canvas[top : middle + 1, left] = 1.0
        if tr:
            canvas[top : middle + 1, right] = 1.0
        if bl:
            canvas[middle : bottom + 1, left] = 1.0
        if br:
            canvas[middle : bottom + 1, right] = 1.0
    images += noise * torch.randn(images.shape, generator=g)
    return images.clamp(0, 1), labels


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


class DigitNet(nn.Module):
    """A three-layer MLP for 16×16 seven-segment digits: 256 → 256 → 256 → 10."""

    def __init__(self, hidden: int = 256) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(256, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.fc1(self.flatten(x)))
        return self.head(torch.relu(self.fc2(h)))


@contextlib.contextmanager
def single_thread() -> Iterator[None]:
    """Run a block with one intra-op thread, then restore the previous count.

    Matmuls as small as this classifier's gain nothing from several threads,
    and on a busy machine the threads spend their time waiting for each other.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@functools.cache
def _trained_state(steps: int = 300) -> dict[str, torch.Tensor]:
    """Train DigitNet once and keep its weights (the cache is per process)."""
    x, y = segment_digits(n=2048, seed=0)
    generator = torch.Generator().manual_seed(0)
    # fork_rng: the layer initialisation uses the global RNG, which a demo
    # must not leave changed.
    with torch.random.fork_rng():
        torch.manual_seed(0)
        model = DigitNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    with single_thread():
        for _ in range(steps):
            idx = torch.randint(0, len(x), (128,), generator=generator)
            loss = nn.functional.cross_entropy(model(x[idx]), y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def trained_classifier() -> DigitNet:
    """A fresh copy of the trained classifier, in eval mode."""
    model = DigitNet()
    model.load_state_dict(_trained_state())
    return model.eval()


@functools.cache
def _test_set() -> tuple[torch.Tensor, torch.Tensor]:
    return segment_digits(n=1024, seed=1)


def test_set() -> tuple[torch.Tensor, torch.Tensor]:
    """Held-out digits (a different seed from the training set)."""
    return _test_set()


def sqnr_db(reference: torch.Tensor, approx: torch.Tensor) -> float:
    """Signal-to-quantization-noise ratio in dB: higher is closer.

    Each extra bit of an ideal uniform quantizer adds about 6 dB.
    """
    noise = (reference - approx).float().norm()
    if float(noise) == 0.0:
        return float("inf")
    return float(20 * torch.log10(reference.float().norm() / noise))


aoq = import_quietly("torchao.quantization")


qat = import_quietly("torchao.quantization.qat")


qat_linear = import_quietly("torchao.quantization.qat.linear")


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


def prepare_and_convert(bits: int = 4) -> dict[str, Any]:
    """The two steps of QATConfig on the trained classifier, and what each one swaps."""
    x, y = test_set()
    base = aoq.Int8DynamicActivationIntxWeightConfig(
        weight_dtype=getattr(torch, f"int{bits}"), weight_granularity=aoq.PerGroup(32)
    )
    model = trained_classifier()
    with torch.no_grad():
        float_logits = model(x)
    # Step 1: prepare. Each Linear becomes a FakeQuantizedLinear, a Linear that
    # runs its input and weight through fake quantizers first. Weights stay float
    # Parameters, so any optimizer can train them.
    aoq.quantize_(model, qat.QATConfig(base, step="prepare"))
    prepared = _modules(model)
    with torch.no_grad():
        fake_logits = model(x)
        # The quantizers can be switched off per layer, for example to warm up
        # in float or to compare. Off means exactly the float model.
        model.apply(qat_linear.disable_linear_fake_quant)
        off_logits = model(x)
        model.apply(qat_linear.enable_linear_fake_quant)
        on_again = model(x)
    # Step 2: convert. The same base config now really quantizes: fake
    # quantized layers become plain Linears with quantized weight subclasses.
    aoq.quantize_(model, qat.QATConfig(base, step=qat.QATStep.CONVERT))
    with torch.no_grad():
        converted_logits = model(x)

    # Which PTQ configs can serve as a QAT base config here?
    bases = {
        "Int8DynamicActivationIntxWeightConfig": base,
        "IntxWeightOnlyConfig": aoq.IntxWeightOnlyConfig(weight_dtype=torch.int4),
        "Int8WeightOnlyConfig": aoq.Int8WeightOnlyConfig(),
        "Float8DynamicActivationFloat8WeightConfig": (
            aoq.Float8DynamicActivationFloat8WeightConfig()
        ),
    }
    support = []
    for name, config in bases.items():
        # A one-layer stand-in: the question is only whether the config is accepted.
        trial = nn.Sequential(nn.Linear(64, 64))
        row = {"base config": name}
        for step in (qat.QATStep.PREPARE, qat.QATStep.CONVERT):
            try:
                aoq.quantize_(trial, qat.QATConfig(config, step=step))
                row[step.value] = "ok"
            except (ValueError, AssertionError, ImportError, RuntimeError) as err:
                row[step.value] = _first_line(err, 90)
                break
        support.append(row)
    return {
        "after prepare": prepared,
        "after convert": _modules(model),
        "facts": {
            "QATStep members": [s.value for s in qat.QATStep],
            "SQNR fake-quant vs float, dB": sqnr_db(float_logits, fake_logits),
            "fake quant off equals float": bool(torch.equal(off_logits, float_logits)),
            "on again equals first fake-quant pass": bool(torch.equal(on_again, fake_logits)),
            # High: the fake quantizers simulate the converted model's numerics.
            "SQNR converted vs fake-quant, dB": sqnr_db(fake_logits, converted_logits),
            "accuracy float / fake-quant / converted": (
                f"{float((float_logits.argmax(-1) == y).float().mean()):.3f} / "
                f"{float((fake_logits.argmax(-1) == y).float().mean()):.3f} / "
                f"{float((converted_logits.argmax(-1) == y).float().mean()):.3f}"
            ),
        },
        "base config support": support,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(prepare_and_convert())
