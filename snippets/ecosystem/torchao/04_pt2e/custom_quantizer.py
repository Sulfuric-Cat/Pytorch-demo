"""A Quantizer from scratch: prepare, calibrate, convert

From torch-tour torchao/04, PT2E graph quantization. Runs on its own; needs torch.

Generated from src/torch_tour/ecosystem/torchao/t04_pt2e.py by tools/snippets.py. Edit that file, not this one.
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
import warnings
from collections import Counter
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


pt2e = import_quietly("torchao.quantization.pt2e")


qpt2e = import_quietly("torchao.quantization.pt2e.quantize_pt2e")


quantizer_api = import_quietly("torchao.quantization.pt2e.quantizer")


class LinearInt8Quantizer(quantizer_api.Quantizer if quantizer_api else object):  # type: ignore[misc]
    """A complete Quantizer in a few lines: int8 static quantization of every linear.

    A Quantizer only annotates. For each node it wants quantized it records a
    QuantizationSpec per input edge and for the output; prepare_pt2e turns
    each spec into an observer, convert_pt2e into a q/dq pair.
    """

    def __init__(self, per_channel: bool = True, share_relu: bool = True, qat: bool = False):
        super().__init__()
        self.per_channel = per_channel
        self.share_relu = share_relu
        self.qat = qat

    def _act_spec(self) -> Any:
        # Static activation quantization: one scale for the whole tensor,
        # learned from calibration data. HistogramObserver searches for a
        # clipping range that minimises error instead of taking the raw min/max.
        ctor = pt2e.HistogramObserver.with_args(eps=2**-12)
        if self.qat:
            # For QAT the observer sits inside a fake quantizer, so training
            # sees the rounding.
            ctor = pt2e.FusedMovingAvgObsFakeQuantize.with_args(
                observer=pt2e.MovingAverageMinMaxObserver,
                quant_min=-128,
                quant_max=127,
                dtype=torch.int8,
                eps=2**-12,
            )
        return quantizer_api.QuantizationSpec(
            dtype=torch.int8,
            quant_min=-128,
            quant_max=127,
            qscheme=torch.per_tensor_affine,
            is_dynamic=False,
            observer_or_fake_quant_ctr=ctor,
        )

    def _weight_spec(self) -> Any:
        observer = pt2e.PerChannelMinMaxObserver if self.per_channel else pt2e.MinMaxObserver
        qscheme = torch.per_channel_symmetric if self.per_channel else torch.per_tensor_symmetric
        ctor = observer.with_args(eps=2**-12)
        if self.qat:
            ctor = pt2e.FusedMovingAvgObsFakeQuantize.with_args(
                observer=pt2e.MovingAveragePerChannelMinMaxObserver
                if self.per_channel
                else pt2e.MovingAverageMinMaxObserver,
                quant_min=-127,
                quant_max=127,
                dtype=torch.int8,
                qscheme=qscheme,
                eps=2**-12,
            )
        # Weights are symmetric (zero point 0) with the range -127..127, which
        # integer kernels prefer: no zero-point correction term in the matmul.
        return quantizer_api.QuantizationSpec(
            dtype=torch.int8,
            quant_min=-127,
            quant_max=127,
            qscheme=qscheme,
            ch_axis=0,
            is_dynamic=False,
            observer_or_fake_quant_ctr=ctor,
        )

    def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
        act, weight = self._act_spec(), self._weight_spec()
        for node in model.graph.nodes:
            if node.op != "call_function" or node.target != torch.ops.aten.linear.default:
                continue
            x, w = node.args[0], node.args[1]
            node.meta["quantization_annotation"] = quantizer_api.QuantizationAnnotation(
                input_qspec_map={x: act, w: weight}, output_qspec=act, _annotated=True
            )
            users = list(node.users)
            if (
                self.share_relu
                and len(users) == 1
                and users[0].target == torch.ops.aten.relu.default
            ):
                # ReLU only clips, so its output can reuse the linear's scale:
                # a SharedQuantizationSpec ties the two observers together.
                relu = users[0]
                relu.meta["quantization_annotation"] = quantizer_api.QuantizationAnnotation(
                    input_qspec_map={},
                    output_qspec=quantizer_api.SharedQuantizationSpec(node),
                    _annotated=True,
                )
        return model

    def validate(self, model: torch.fx.GraphModule) -> None:
        """Called after annotate; a real backend checks its constraints here."""


def _target(target: Any) -> str:
    text = str(target)
    return getattr(target, "__name__", text) if text.startswith("<") else text


def graph_rows(gm: torch.fx.GraphModule) -> list[dict[str, Any]]:
    """Nodes as plain rows, for viz.compiler.fx_mermaid."""
    rows = []
    for node in gm.graph.nodes:
        if node.op == "call_module" and node.target == "_guards_fn":
            continue
        target = _target(node.target)
        rows.append(
            {
                "name": node.name,
                "op": node.op,
                "target": target.replace("quantized_decomposed.", "").replace(".default", ""),
                "inputs": [arg.name for arg in node.all_input_nodes],
            }
        )
    return rows


def op_counts(gm: torch.fx.GraphModule) -> dict[str, int]:
    """Operators by name; observer modules are counted by their class."""
    names = Counter(
        _target(n.target).replace(".default", "").replace("quantized_decomposed.", "")
        if n.op == "call_function"
        # get_submodule, not named_modules(): a shared observer is one module
        # under two names, and named_modules() lists it only once.
        else type(gm.get_submodule(n.target)).__name__
        for n in gm.graph.nodes
        if n.op in ("call_function", "call_module") and n.target != "_guards_fn"
    )
    return dict(names.most_common())


def custom_quantizer(
    calibration_batches: int = 4, per_channel: bool = True, share_relu: bool = True
) -> dict[str, Any]:
    """Quantize the trained classifier with LinearInt8Quantizer and look at each stage."""
    x, y = test_set()
    model = trained_classifier()
    with torch.no_grad():
        reference = model(x)
    # Step 1: capture. PT2E works on the module that torch.export produces.
    exported = torch.export.export(model, (x[:8],)).module()
    # prepare_pt2e and convert_pt2e rewrite the graph in place, so each stage
    # is recorded before the next one changes it.
    rows = {"exported": graph_rows(exported)}
    counts = {"exported": op_counts(exported)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Step 2: prepare. The quantizer annotates; prepare inserts observers.
        prepared = qpt2e.prepare_pt2e(exported, LinearInt8Quantizer(per_channel, share_relu))
        rows["prepared"], counts["prepared"] = graph_rows(prepared), op_counts(prepared)
        observers_before = sum(1 for n, _ in prepared.named_modules() if "activation_post" in n)
        # Step 3: calibrate. Running data through records value ranges.
        with torch.no_grad():
            for batch in x.split(len(x) // max(calibration_batches, 1))[:calibration_batches]:
                prepared(batch)
        observers = [
            {
                "observer": name,
                "type": type(module).__name__,
                "min": float(module.min_val.min()) if module.min_val.numel() else None,
                "max": float(module.max_val.max()) if module.max_val.numel() else None,
                "scales": int(module.calculate_qparams()[0].numel()),
            }
            for name, module in prepared.named_modules()
            if "activation_post_process" in name
        ]
        # Step 4: convert. Observers become q/dq pairs with frozen parameters.
        converted = qpt2e.convert_pt2e(prepared)
        rows["converted"], counts["converted"] = graph_rows(converted), op_counts(converted)
    with torch.no_grad():
        out = converted(x)
    return {
        "rows": rows,
        "op counts": counts,
        "observers": observers,
        "facts": {
            "observers inserted by prepare": observers_before,
            "q/dq nodes after convert": sum(
                count for op, count in op_counts(converted).items() if "quantize" in op
            ),
            "SQNR of the logits, dB": sqnr_db(reference, out),
            "max |logit difference|": float((reference - out).abs().max()),
            "accuracy float / quantized": f"{float((reference.argmax(-1) == y).float().mean()):.3f}"
            f" / {float((out.argmax(-1) == y).float().mean()):.3f}",
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(custom_quantizer())
