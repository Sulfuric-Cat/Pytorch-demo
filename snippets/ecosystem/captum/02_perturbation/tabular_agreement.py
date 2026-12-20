"""Six methods on a tabular model: agreement and cost

From torch-tour captum/02, Perturbation-based attribution. Runs on its own; needs captum, torch.

Generated from src/torch_tour/ecosystem/captum/t02_perturbation.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.metadata
import importlib.util
import os
import platform
import shutil
import sys
import time
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cache
from typing import Any

import captum.attr as attr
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


def missing(*names: str) -> Capability | None:
    """The first missing capability, or None when everything is there."""
    for name in names:
        cap = capability(name)
        if not cap.ok:
            return cap
    return None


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


@contextlib.contextmanager
def one_thread() -> Iterator[None]:
    """Run tiny-model code on a single thread, then restore the setting.

    For tensors this small the thread pool costs more than the arithmetic, and
    on a busy machine the hand-offs stall: 60 training steps of the CNN below
    took 0.4 s on one thread and 8 s on four while other processes were busy.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@contextlib.contextmanager
def quiet() -> Iterator[None]:
    """Hide Captum's informational UserWarnings for the enclosed code.

    Captum warns every time it sets requires_grad on an input or hooks a
    ReLU. The messages are true but repeat dozens of times in a gallery.
    catch_warnings restores the warning filters on exit.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        yield


FEATURES = ("a: linear", "b: sine", "c: weak", "d: noise", "e: noise", "f: noise")


class ForwardCounter:
    """Wrap a model and count how often, and on how many rows, it is called.

    Perturbation methods accept any callable as `forward_func`, so the count
    costs nothing to collect. Rows matter more than calls: batching
    (`perturbations_per_eval`) cuts the calls but not the work.
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.calls = 0
        self.rows = 0

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        self.rows += x.shape[0]
        with torch.no_grad():
            return self.model(x)


def _require_sklearn() -> None:
    gap = missing("lib:sklearn")
    if gap is not None:
        raise Unavailable(
            "Lime and KernelShap fit their default surrogate with scikit-learn, which is "
            "not installed (the captum extra does not pull it in).",
            "Install scikit-learn into the environment, or use the SGD surrogates.",
        )


def train_tabular(seed: int = 0, steps: int = 150) -> dict[str, Any]:
    """A two-class MLP on six features, of which three matter.

    The label depends on 2a + sin(2b) + 0.5c; d, e and f are noise. A good
    attribution method should rank a > b > c and give the noise little.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(512, 6, generator=g)
    y = (2 * x[:, 0] + torch.sin(2 * x[:, 1]) + 0.5 * x[:, 2] > 0).long()
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 2))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    with one_thread():
        for _ in range(steps):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x), y).backward()
            optimizer.step()
    model.eval().requires_grad_(False)
    with torch.no_grad():
        accuracy = float((model(x).argmax(1) == y).float().mean())
    return {"model": model, "x": x, "y": y, "accuracy": accuracy}


def tabular_agreement(n_examples: int = 8, n_samples: int = 100, seed: int = 0) -> dict[str, Any]:
    """Attribute the same examples with every perturbation method, plus IG for reference.

    Exact ShapleyValues tries every ordering of the 6 features (720 of them),
    so it is the ground truth the sampling methods estimate: ShapleyValueSampling
    samples orderings, KernelShap samples coalitions and fits a weighted
    linear model, Lime fits a local linear model with a similarity kernel.
    FeatureAblation and FeaturePermutation are cheaper and answer slightly
    different questions (remove one feature from the full input; break a
    feature's link with the label by shuffling it across the batch).
    """
    _require_sklearn()
    t = train_tabular(seed)
    model, x = t["model"], t["x"][:n_examples]
    target = 1
    methods = {
        "FeatureAblation": (attr.FeatureAblation, {"perturbations_per_eval": 6}),
        # Permutation shuffles within the batch, so it needs several examples.
        "FeaturePermutation": (attr.FeaturePermutation, {}),
        "ShapleyValueSampling": (
            attr.ShapleyValueSampling,
            {"n_samples": n_samples // 4, "perturbations_per_eval": 6},
        ),
        "ShapleyValues": (attr.ShapleyValues, {"perturbations_per_eval": 120}),
        "Lime": (attr.Lime, {"n_samples": n_samples, "perturbations_per_eval": 50}),
        "KernelShap": (attr.KernelShap, {"n_samples": n_samples, "perturbations_per_eval": 50}),
    }
    results: dict[str, torch.Tensor] = {}
    rows = []
    with quiet(), one_thread():
        # Lime and KernelShap sample at random through the global generator.
        torch.manual_seed(seed)
        for name, (cls, kwargs) in methods.items():
            counter = ForwardCounter(model)
            start = time.perf_counter()
            results[name] = cls(counter).attribute(x, target=target, **kwargs)
            rows.append(
                {
                    "method": name,
                    "forward calls": counter.calls,
                    "forward rows": counter.rows,
                    "seconds": time.perf_counter() - start,
                }
            )
        start = time.perf_counter()
        x_grad = x.clone().requires_grad_()
        results["IntegratedGradients"] = attr.IntegratedGradients(model).attribute(
            x_grad, target=target
        )
        rows.append(
            {
                "method": "IntegratedGradients",
                "forward calls": "50 steps, with gradients",
                "forward rows": n_examples * 50,
                "seconds": time.perf_counter() - start,
            }
        )
    names = list(results)
    flat = torch.stack([results[n].detach().flatten() for n in names])
    exact = results["ShapleyValues"].detach()
    for row in rows:
        row["mean |error| vs exact Shapley"] = float(
            (results[row["method"]].detach() - exact).abs().mean()
        )
    return {
        "features": list(FEATURES),
        "mean |attribution| per feature": {
            n: dict(zip(FEATURES, results[n].detach().abs().mean(0).tolist(), strict=True))
            for n in names
        },
        "methods": names,
        "correlation": torch.corrcoef(flat),
        "rows": rows,
        "model accuracy": t["accuracy"],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(tabular_agreement())
