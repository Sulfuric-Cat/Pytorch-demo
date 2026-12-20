"""Training on synthetic clicks

From torch-tour torchrec/03, Models and training. Runs on its own; needs torch.

Generated from src/torch_tour/ecosystem/torchrec/t03_models.py by tools/snippets.py. Edit that file, not this one.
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
import time
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import cache
from types import ModuleType
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class Step:
    """What happened in one optimizer step."""

    step: int
    loss: float
    lr: float
    grad_norm: float  # global L2 norm of all gradients, before any clipping
    seconds: float  # wall time since the loop started
    metrics: dict[str, float] = field(default_factory=dict)
    # Per-parameter gradient norms, only filled when `per_layer=True`.
    layer_grad_norms: dict[str, float] = field(default_factory=dict)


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


dlrm = import_torchrec("torchrec.models.dlrm")


deepfm_models = import_torchrec("torchrec.models.deepfm")


data_utils = import_torchrec("torchrec.datasets.utils")


keyed = import_torchrec("torchrec.optim.keyed")


rowwise = import_torchrec("torchrec.optim.rowwise_adagrad")


warmup = import_torchrec("torchrec.optim.warmup")


clipping = import_torchrec("torchrec.optim.clipping")


KEYS = ("user", "item", "history")


@dataclass
class ClickWorld:
    """The hidden truth behind the synthetic clicks: latent vectors per id."""

    users: torch.Tensor
    items: torch.Tensor
    dense_weight: torch.Tensor
    bias: float


def make_world(rows: int = 60, dim: int = 4, num_dense: int = 4, seed: int = 0) -> ClickWorld:
    g = torch.Generator().manual_seed(seed)
    return ClickWorld(
        users=torch.randn(rows, dim, generator=g),
        items=torch.randn(rows, dim, generator=g),
        dense_weight=torch.randn(num_dense, generator=g) * 0.5,
        bias=-0.5,
    )


def click_batch(
    world: ClickWorld, batch_size: int, generator: torch.Generator
) -> tuple[Any, torch.Tensor]:
    """One Batch of synthetic clicks plus the true click probabilities.

    The click logit is <user, item> + 0.5 <mean of history items, item> +
    dense . w + bias: exactly the kind of pairwise interaction DLRM's dot
    products can represent, so a model can get close to the oracle.
    """
    rows = world.users.shape[0]
    user = torch.randint(0, rows, (batch_size,), generator=generator)
    item = torch.randint(0, rows, (batch_size,), generator=generator)
    history_len = torch.randint(0, 5, (batch_size,), generator=generator)
    history = torch.randint(0, rows, (int(history_len.sum()),), generator=generator)
    dense = torch.randn(batch_size, world.dense_weight.numel(), generator=generator)

    offsets = torch.cat([torch.zeros(1, dtype=torch.long), history_len.cumsum(0)])
    sample_of = torch.repeat_interleave(torch.arange(batch_size), history_len)
    history_sum = torch.zeros(batch_size, world.items.shape[1]).index_add_(
        0, sample_of, world.items[history]
    )
    history_mean = history_sum / history_len.clamp(min=1).unsqueeze(1)
    logit = (
        (world.users[user] * world.items[item]).sum(1)
        + 0.5 * (history_mean * world.items[item]).sum(1)
        + dense @ world.dense_weight
        + world.bias
    )
    prob = torch.sigmoid(logit)
    labels = torch.bernoulli(prob, generator=generator)
    sparse = jagged.KeyedJaggedTensor.from_offsets_sync(
        keys=list(KEYS),
        values=torch.cat([user, item, history]),
        offsets=torch.cat(
            [
                torch.arange(2 * batch_size),
                2 * batch_size + offsets,
            ]
        ),
    )
    return data_utils.Batch(dense_features=dense, sparse_features=sparse, labels=labels), prob


def auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Area under the ROC curve: the chance a random click outranks a random non-click.

    Computed from ranks (Mann-Whitney U), which is exact when scores do not tie.
    torchrec/04 computes the same number with torchrec.metrics.
    """
    order = scores.argsort()
    ranks = torch.empty_like(order, dtype=torch.float64)
    ranks[order] = torch.arange(1, len(scores) + 1, dtype=torch.float64)
    positive = labels.bool()
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def build_model(
    kind: str = "DLRM", rows: int = 60, dim: int = 4, num_dense: int = 4, seed: int = 0
) -> nn.Module:
    """One of the reference models over three sparse features of the same dimension.

    DLRM needs every table to share one embedding dimension, because the dense
    features are projected into the same space and everything is compared by
    dot products. The last dense layer must therefore output `dim`.
    """
    torch.manual_seed(seed)
    tables = [
        configs.EmbeddingBagConfig(
            name=f"t_{key}", embedding_dim=dim, num_embeddings=rows, feature_names=[key]
        )
        for key in ("user", "item")
    ]
    # History and the candidate item share the item table (see torchrec/02).
    tables[1].feature_names.append("history")
    ebc = modules.EmbeddingBagCollection(tables=tables)
    if kind == "DLRM":
        return dlrm.DLRM(
            embedding_bag_collection=ebc,
            dense_in_features=num_dense,
            dense_arch_layer_sizes=[16, dim],
            over_arch_layer_sizes=[16, 1],
        )
    if kind == "DLRM_DCN":
        return dlrm.DLRM_DCN(
            embedding_bag_collection=ebc,
            dense_in_features=num_dense,
            dense_arch_layer_sizes=[16, dim],
            over_arch_layer_sizes=[16, 1],
            dcn_num_layers=2,
            dcn_low_rank_dim=4,
        )
    if kind == "DLRM_Projection":
        return dlrm.DLRM_Projection(
            embedding_bag_collection=ebc,
            dense_in_features=num_dense,
            dense_arch_layer_sizes=[16, dim],
            over_arch_layer_sizes=[16, 1],
            interaction_branch1_layer_sizes=[8, 2 * dim],
            interaction_branch2_layer_sizes=[8, 2 * dim],
        )
    if kind == "SimpleDeepFMNN":
        return deepfm_models.SimpleDeepFMNN(
            num_dense_features=num_dense,
            embedding_bag_collection=ebc,
            hidden_layer_size=16,
            deep_fm_dimension=8,
        )
    raise ValueError(f"unknown model {kind!r}")


def outputs_probability(model: nn.Module) -> bool:
    """SimpleDeepFMNN ends in a Sigmoid (despite its docstring saying "logits")."""
    return isinstance(model, deepfm_models.SimpleDeepFMNN)


@contextlib.contextmanager
def single_thread() -> Iterator[None]:
    """Run tiny models on one intra-op thread, and restore the setting afterwards.

    For layers this small, splitting each kernel across threads costs more in
    synchronisation than it saves; on a busy machine a step went from about
    4 ms to 150 ms with four threads.
    """
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(before)


def make_optimizer(model: nn.Module, lr: float, warmup_iters: int, clip: float) -> Any:
    """Row-wise Adagrad for the tables, Adam with warm-up for the rest, clipped.

    WarmupOptimizer writes one learning rate into *every* param group it
    wraps, so it wraps only the dense optimizer; the embedding optimizer keeps
    its own rate. CombinedOptimizer then steps both, and the clipping wrapper
    sees all gradients at once.
    """
    named = dict(model.named_parameters())
    sparse = {n: p for n, p in named.items() if "embedding_bags" in n}
    dense = {n: p for n, p in named.items() if n not in sparse}
    sparse_opt = keyed.KeyedOptimizerWrapper(
        sparse, lambda params: rowwise.RowWiseAdagrad(params, lr=lr * 10)
    )
    dense_opt = warmup.WarmupOptimizer(
        keyed.KeyedOptimizerWrapper(dense, lambda params: torch.optim.Adam(params, lr=lr)),
        stages=[
            warmup.WarmupStage(
                policy=warmup.WarmupPolicy.LINEAR, max_iters=max(warmup_iters, 1), value=0.1
            )
        ],
        lr=lr,
    )
    combined = keyed.CombinedOptimizer([("sparse", sparse_opt), ("dense", dense_opt)])
    return clipping.GradientClippingOptimizer(
        combined,
        clipping=clipping.GradientClipping.NORM,
        max_gradient=clip,
        track_grad_norm=True,
    )


def train_click_model(
    kind: str = "DLRM",
    steps: int = 500,
    batch_size: int = 256,
    lr: float = 0.01,
    warmup_iters: int = 30,
    clip: float = 5.0,
    eval_every: int = 10,
    seed: int = 0,
    writer: Any = None,
    result: dict[str, Any] | None = None,
) -> Iterator[Step]:
    """Train a reference model and yield loss, learning rate, gradient norm and AUC.

    The clicks come from `click_batch`, whose true probabilities are known, so
    the held-out AUC of those probabilities ("oracle AUC") is the ceiling any
    model can reach. A fresh batch every step means no sample is seen twice.
    """
    world = make_world(seed=seed)
    data_g = torch.Generator().manual_seed(seed + 1)
    eval_batch, eval_prob = click_batch(world, 4096, torch.Generator().manual_seed(seed + 2))
    oracle = auc(eval_prob, eval_batch.labels)
    model = build_model(kind, seed=seed)
    optimizer = make_optimizer(model, lr, warmup_iters, clip)
    probability = outputs_probability(model)

    def loss_fn(out: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # SimpleDeepFMNN already applies a Sigmoid; the DLRMs return logits.
        if probability:
            return F.binary_cross_entropy(out.squeeze(-1).clamp(1e-6, 1 - 1e-6), labels)
        return F.binary_cross_entropy_with_logits(out.squeeze(-1), labels)

    def evaluate() -> float:
        model.eval()
        with torch.no_grad():
            scores = model(eval_batch.dense_features, eval_batch.sparse_features).squeeze(-1)
        model.train()
        return auc(scores, eval_batch.labels)

    with single_thread():
        start = time.perf_counter()
        eval_auc = evaluate()
        model.train()
        for step in range(1, steps + 1):
            batch, _ = click_batch(world, batch_size, data_g)
            optimizer.zero_grad()
            loss = loss_fn(model(batch.dense_features, batch.sparse_features), batch.labels)
            loss.backward()
            optimizer.step()
            if step % eval_every == 0 or step == steps:
                eval_auc = evaluate()
            record = Step(
                step=step,
                loss=float(loss.detach()),
                # The dense optimizer's rate, which follows the warm-up schedule.
                lr=float(list(optimizer.param_groups)[-1]["lr"]),
                grad_norm=float(optimizer.last_total_grad_norm),
                seconds=time.perf_counter() - start,
                metrics={"eval_auc": eval_auc, "oracle_auc": oracle},
            )
            if writer is not None:
                writer.add_scalar("train/loss", record.loss, step)
                writer.add_scalar("train/lr", record.lr, step)
                writer.add_scalar("train/grad_norm", record.grad_norm, step)
                writer.add_scalar("eval/auc", eval_auc, step)
            yield record
    if writer is not None:
        writer.flush()
    if result is not None:
        result.update(
            {
                "model": kind,
                "parameters": sum(p.numel() for p in model.parameters()),
                "final eval AUC": round(eval_auc, 4),
                "oracle AUC (true probabilities)": round(oracle, 4),
                "eval click rate": round(float(eval_batch.labels.mean()), 4),
                "optimizer state keys (first 3)": list(optimizer.state_dict()["state"])[:3],
            }
        )


if __name__ == "__main__":
    from pprint import pprint

    # The demo is a generator: it yields as it goes. Print the last result.
    *_, result = train_click_model()
    pprint(result)
