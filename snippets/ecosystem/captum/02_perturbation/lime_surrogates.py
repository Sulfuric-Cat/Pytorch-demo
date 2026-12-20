"""Lime surrogates: the same samples, different linear models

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

import captum._utils.models.linear_model as linear_models
import captum._utils.models.model as surrogate_base
import captum.attr as attr
import torch
from torch import nn


def _generator(seed: int) -> torch.Generator:
    # A private Generator keeps the global RNG untouched, so calling a data
    # helper never changes the random numbers of the demo that called it.
    return torch.Generator().manual_seed(seed)


def shapes_images(
    n: int = 256, size: int = 16, noise: float = 0.1, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tiny grayscale images of three shapes (0 horizontal bar, 1 vertical bar, 2 square).

    Small enough for a CNN to learn in a second, and simple enough that the
    learned filters are recognisable as edge detectors.
    """
    g = _generator(seed)
    images = torch.zeros(n, 1, size, size)
    labels = torch.randint(0, 3, (n,), generator=g)
    for i, label in enumerate(labels.tolist()):
        r = int(torch.randint(2, size - 6, (1,), generator=g))
        c = int(torch.randint(2, size - 6, (1,), generator=g))
        if label == 0:
            images[i, 0, r : r + 2, 1 : size - 1] = 1.0
        elif label == 1:
            images[i, 0, 1 : size - 1, c : c + 2] = 1.0
        else:
            images[i, 0, r : r + 5, c : c + 5] = 1.0
    images += noise * torch.randn(images.shape, generator=g)
    return images.clamp(0, 1), labels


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


CLASSES = ("horizontal bar", "vertical bar", "square")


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


class ShapesCNN(nn.Module):
    """conv 3x3 -> ReLU -> max pool -> conv 3x3 -> ReLU -> average pool to 2x2 -> linear.

    Every ReLU is its own module and used once: DeepLift, GuidedBackprop and
    LRP replace the backward pass of each nonlinearity through module hooks,
    so a functional `torch.relu` or a reused ReLU module would be invisible
    to them (or double counted). The flatten is done in forward because LRP
    only accepts layer types it has rules for.
    """

    def __init__(self, channels: int = 6, classes: int = 3) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, channels, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(channels, 8, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.avgpool = nn.AdaptiveAvgPool2d(2)
        self.fc = nn.Linear(8 * 2 * 2, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.relu1(self.conv1(x)))
        x = self.avgpool(self.relu2(self.conv2(x)))
        return self.fc(x.flatten(1))


def train_shapes(
    steps: int = 30, noise: float = 0.2, seed: int = 0, n_train: int = 192
) -> dict[str, Any]:
    """Train `ShapesCNN` full-batch on synthetic bar and square images.

    Every Captum demo calls this itself instead of sharing a cached model, so
    no demo can see state left behind by another (LRP, for example, attaches
    a `rule` attribute to every layer it visits).
    """
    x_train, y_train = shapes_images(n_train, noise=noise, seed=seed)
    # A different seed gives new images: validation data, not a copy.
    x_val, y_val = shapes_images(64, noise=noise, seed=seed + 1000)
    torch.manual_seed(seed)
    model = ShapesCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    with one_thread():
        for _ in range(steps):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x_train), y_train).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            accuracy = float((model(x_val).argmax(1) == y_val).float().mean())
    # Attribution needs gradients with respect to the input only. Freezing the
    # weights keeps the backward passes from filling .grad on every parameter.
    model.requires_grad_(False)
    return {
        "model": model,
        "x_train": x_train,
        "y_train": y_train,
        "x_val": x_val,
        "y_val": y_val,
        "accuracy": accuracy,
    }


def pick(
    trained: dict[str, Any], index: int, target: str = "predicted"
) -> tuple[torch.Tensor, int, dict[str, Any]]:
    """One validation image (1, 1, 16, 16), the class to explain, and facts about it."""
    image = trained["x_val"][index : index + 1].clone()
    with torch.no_grad():
        probs = trained["model"](image).softmax(-1)[0]
    predicted = int(probs.argmax())
    cls = predicted if target == "predicted" else CLASSES.index(target)
    facts = {
        "true class": CLASSES[int(trained["y_val"][index])],
        "predicted class": CLASSES[predicted],
        "explained class": CLASSES[cls],
        "probabilities": {c: round(float(p), 3) for c, p in zip(CLASSES, probs, strict=True)},
        "validation accuracy": trained["accuracy"],
    }
    return image, cls, facts


MASKS = ("pixels", "2x2 blocks", "4x4 blocks", "rows", "columns", "quadrants")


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


def feature_mask(kind: str, size: int = 16) -> torch.Tensor:
    """Group pixels into features: every pixel with the same id moves together."""
    rows = torch.arange(size).view(size, 1).expand(size, size)
    cols = torch.arange(size).view(1, size).expand(size, size)
    if kind == "pixels":
        mask = rows * size + cols
    elif kind in ("2x2 blocks", "4x4 blocks"):
        block = int(kind[0])
        mask = (rows // block) * (size // block) + cols // block
    elif kind == "rows":
        mask = rows
    elif kind == "columns":
        mask = cols
    elif kind == "quadrants":
        mask = (rows // (size // 2)) * 2 + cols // (size // 2)
    else:
        raise ValueError(f"unknown mask {kind!r}; choose one of {MASKS}")
    # Shape (1, 1, H, W) broadcasts over the batch and channel of the input.
    return mask.reshape(1, 1, size, size).contiguous()


def _surrogates() -> dict[str, Any]:
    """Each surrogate class of captum._utils.models.linear_model, freshly built."""
    lm = linear_models
    return {
        "SkLearnLasso (Lime default)": lambda: lm.SkLearnLasso(alpha=0.01),
        "SkLearnRidge": lambda: lm.SkLearnRidge(alpha=1.0),
        "SkLearnLinearRegression": lambda: lm.SkLearnLinearRegression(),
        # Any sklearn linear estimator by its dotted name under sklearn.
        "SkLearnLinearModel(ElasticNet)": lambda: lm.SkLearnLinearModel(
            "linear_model.ElasticNet", alpha=0.01
        ),
        "SGDLasso": lambda: lm.SGDLasso(),
        "SGDRidge": lambda: lm.SGDRidge(),
    }


def lime_surrogates(
    index: int = 0, n_samples: int = 200, mask: str = "4x4 blocks", seed: int = 0
) -> dict[str, Any]:
    """Fit Lime with each surrogate linear model on the same image and superpixels.

    Lime draws `n_samples` random on/off patterns of the superpixels, runs the
    model on each, and fits a weighted linear model from pattern to score; its
    coefficients are the attributions. The scikit-learn surrogates agree with
    each other. The SGD ones (pure torch, no scikit-learn needed) are trained
    with Captum's defaults: SGDLasso and SGDRidge use a regularisation weight
    of 1.0 and stop early, so their coefficients come out shrunk and flatter.
    `representation()` returns the fitted coefficients, one per superpixel.
    """
    trained = train_shapes(seed=seed)
    image, cls, facts = pick(trained, index)
    groups = feature_mask(mask)
    sklearn_gap = missing("lib:sklearn")
    maps, rows = {}, []
    with quiet(), one_thread():
        for name, make in _surrogates().items():
            if name.startswith("SkLearn") and sklearn_gap is not None:
                continue
            surrogate = make()
            counter = ForwardCounter(trained["model"])
            # Same seed for every surrogate: the same perturbation samples.
            torch.manual_seed(seed)
            start = time.perf_counter()
            result = attr.Lime(counter, interpretable_model=surrogate).attribute(
                image,
                target=cls,
                feature_mask=groups,
                n_samples=n_samples,
                perturbations_per_eval=50,
            )
            coefficients = surrogate.representation().flatten()
            maps[name] = result[0, 0]
            # All surrogates implement captum's Model interface (fit and
            # representation); the two families differ in how they fit.
            family = (
                "SGDLinearModel"
                if isinstance(surrogate, linear_models.SGDLinearModel)
                else "SkLearnLinearModel"
            )
            rows.append(
                {
                    "surrogate": name,
                    "family": family,
                    "is a Model": isinstance(surrogate, surrogate_base.Model),
                    "nonzero coefficients": int((coefficients.abs() > 1e-6).sum()),
                    "largest |coefficient|": float(coefficients.abs().max()),
                    "forward rows": counter.rows,
                    "seconds": time.perf_counter() - start,
                }
            )
    out = {"image": image[0, 0], "maps": maps, "rows": rows, **facts}
    if sklearn_gap is not None:
        out["note"] = "scikit-learn is not installed: only the SGD surrogates ran."
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(lime_surrogates())
