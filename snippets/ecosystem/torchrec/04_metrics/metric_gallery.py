"""Gallery: every metric that runs on predictions and labels

From torch-tour torchrec/04, Metrics. Runs on its own; needs torch.

Generated from src/torch_tour/ecosystem/torchrec/t04_metrics.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.metadata
import importlib.util
import logging
import math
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


metric_module = import_torchrec("torchrec.metrics.metric_module")


metrics_config = import_torchrec("torchrec.metrics.metrics_config")


rec_metric = import_torchrec("torchrec.metrics.rec_metric")


throughput = import_torchrec("torchrec.metrics.throughput")


def gallery() -> dict[str, str]:
    """Metric module file -> class, for every metric the gallery runs.

    Each class lives in torchrec.metrics.<file>. Left out: metrics that need
    inputs beyond predictions, labels and weights (GAUC, segmented NE, session
    metrics, multiclass recall, tensor-weighted average, output, tower QPS)
    and HindsightTargetPR, whose window curve held uninitialised values here.
    """
    return {
        "ne": "NEMetric",
        "auc": "AUCMetric",
        "calibration": "CalibrationMetric",
        "ctr": "CTRMetric",
        "accuracy": "AccuracyMetric",
        "precision": "PrecisionMetric",
        "recall": "RecallMetric",
        "mse": "MSEMetric",
        "mae": "MAEMetric",
        "nmse": "NMSEMetric",
        "auprc": "AUPRCMetric",
        "rauc": "RAUCMetric",
        "xauc": "XAUCMetric",
        "ne_positive": "NEPositiveMetric",
        "unweighted_ne": "UnweightedNEMetric",
        "cali_free_ne": "CaliFreeNEMetric",
        "ne_with_recalibration": "RecalibratedNEMetric",
        "calibration_with_recalibration": "RecalibratedCalibrationMetric",
        "serving_ne": "ServingNEMetric",
        "serving_calibration": "ServingCalibrationMetric",
        "weighted_avg": "WeightedAvgMetric",
        "average": "AverageMetric",
        "weighted_sum_predictions": "WeightedSumPredictionsMetric",
        "num_positive_samples": "NumPositiveSamplesMetric",
        "sum_weights": "SumWeightsMetric",
        "num_missing_labels": "NumMissingLabelsMetric",
        "scalar": "ScalarMetric",
    }


GALLERY = gallery()


def _entropy(rate: float) -> float:
    return -(rate * math.log(rate) + (1 - rate) * math.log(1 - rate))


def normalized_entropy(p: torch.Tensor, y: torch.Tensor, w: torch.Tensor | None = None) -> float:
    """Log loss divided by the log loss of always predicting the average click rate.

    NE = 1 means "no better than knowing the base rate"; lower is better. The
    normalisation makes days with different click rates comparable.
    """
    w = torch.ones_like(p) if w is None else w
    p = p.double().clamp(1e-7, 1 - 1e-7)
    cross_entropy = -(w * (y * p.log() + (1 - y) * (1 - p).log())).sum() / w.sum()
    return float(cross_entropy / _entropy(float((w * y).sum() / w.sum())))


def rank_auc(p: torch.Tensor, y: torch.Tensor) -> float:
    """Unweighted AUC from ranks: the chance a click outscores a non-click."""
    order = p.argsort()
    ranks = torch.empty(len(p), dtype=torch.float64)
    ranks[order] = torch.arange(1, len(p) + 1, dtype=torch.float64)
    pos = y.bool()
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def metric_gallery(samples: int = 2000, weighted: bool = False, seed: int = 0) -> dict[str, Any]:
    """Build a RecMetricModule from metric classes and compare with direct formulas.

    Every metric class takes the same arguments (world size, rank, batch
    size, tasks, window) and goes into a RecMetricList. Weights scale each
    example's contribution, for example to undo down-sampling of negatives.
    """
    g = torch.Generator().manual_seed(seed)
    p = torch.rand(samples, generator=g).clamp(1e-3, 1 - 1e-3)
    y = (torch.rand(samples, generator=g) < p).float()
    w = torch.rand(samples, generator=g) * 2 if weighted else torch.ones(samples)
    task = metrics_config.RecTaskInfo(name="click")
    metric_list = []
    for file, cls in GALLERY.items():
        metric_cls = getattr(import_torchrec(f"torchrec.metrics.{file}"), cls)
        metric_list.append(
            metric_cls(
                world_size=1, my_rank=0, batch_size=samples, tasks=[task], window_size=samples
            )
        )
    assert all(isinstance(m, rec_metric.RecMetric) for m in metric_list)
    module = metric_module.RecMetricModule(
        batch_size=samples,
        world_size=1,
        rec_tasks=[task],
        rec_metrics=rec_metric.RecMetricList(metric_list),
        throughput_metric=throughput.ThroughputMetric(
            batch_size=samples, world_size=1, window_seconds=100
        ),
    )
    module.update({"prediction": p, "label": y, "weight": w})
    values = {k: float(v.flatten()[0]) for k, v in module.compute().resolve().items()}

    ws = w.sum()
    pred = (p >= 0.5).float()
    tp = (w * pred * y).sum()
    expected = {
        "ne-click|lifetime_ne": normalized_entropy(p, y, w),
        "unweighted_ne-click|lifetime_unweighted_ne": normalized_entropy(p, y),
        # The AUC formula here is unweighted, so it is only compared without weights.
        "auc-click|window_auc": rank_auc(p, y) if not weighted else None,
        "calibration-click|lifetime_calibration": float((w * p).sum() / (w * y).sum()),
        "ctr-click|lifetime_ctr": float((w * y).sum() / ws),
        "accuracy-click|lifetime_accuracy": float((w * (pred == y)).sum() / ws),
        "precision-click|lifetime_precision": float(tp / (w * pred).sum()),
        "recall-click|lifetime_recall": float(tp / (w * y).sum()),
        "mse-click|lifetime_mse": float((w * (p - y) ** 2).sum() / ws),
        "mse-click|lifetime_rmse": float(((w * (p - y) ** 2).sum() / ws).sqrt()),
        "mae-click|lifetime_mae": float((w * (p - y).abs()).sum() / ws),
        # NMSE: the model's MSE relative to always predicting 1.
        "nmse-click|lifetime_nmse": float((w * (p - y) ** 2).sum() / (w * (1 - y) ** 2).sum()),
        "weighted_avg-click|lifetime_weighted_avg": float((w * p).sum() / ws),
        "average-click|lifetime_label_average": float((w * y).sum() / ws),
        "weighted_sum_predictions-click|lifetime_weighted_sum_predictions": float((w * p).sum()),
        # Weighted too: with weights it is the summed weight of the positives.
        "num_positive_samples-click|lifetime_num_positive_samples": float((w * y).sum()),
        "sum_weights-click|lifetime_sum_weights": float(ws),
        "num_missing_labels-click|lifetime_num_missing_labels": 0.0,
    }
    rows = []
    for key, value in values.items():
        # With window_size = samples the window values repeat the lifetime
        # ones; list a window value only when there is no lifetime twin.
        twin = key.replace("|window_", "|lifetime_")
        if "throughput" in key or (twin != key and twin in values):
            continue
        reference = expected.get(key)
        rows.append(
            {
                "metric": key.split("-", 1)[0],
                "key": key.split("|", 1)[1],
                "value": round(value, 6),
                "direct formula": None if reference is None else round(reference, 6),
                "match": None
                if reference is None
                else math.isclose(value, reference, rel_tol=1e-4, abs_tol=1e-6),
            }
        )
    return {
        "rows": rows,
        "facts": {
            "metrics": len(metric_list),
            "reported values": len(rows),
            "checked against a formula": sum(r["match"] is not None for r in rows),
            "all checked values match": all(r["match"] for r in rows if r["match"] is not None),
            "throughput keys": sorted(k.split("|", 1)[1] for k in values if "throughput" in k),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(metric_gallery())
