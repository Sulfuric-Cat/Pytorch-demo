"""Interpretable embeddings and reference tokens on a sentiment model

From torch-tour captum/03, NoiseTunnel, baselines and visualization. Runs on its own; needs captum, torch.

Generated from src/torch_tour/ecosystem/captum/t03_noise_visualization.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.metadata
import importlib.util
import io
import os
import platform
import shutil
import sys
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cache
from typing import Any

import captum.attr as attr
import captum.attr._utils.visualization as visualization
import torch
from torch import nn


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


POSITIVE = ("good", "great", "fun", "love")


NEGATIVE = ("bad", "awful", "boring", "hate")


NEUTRAL = ("the", "movie", "was", "a", "plot", "and", "very", "film", "actors", "story")


VOCAB = ("<pad>", *POSITIVE, *NEGATIVE, *NEUTRAL)


PAD = 0


def make_sentences(n: int, length: int = 6, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Random six-word "reviews" with one or two sentiment words; the label is their balance."""
    g = torch.Generator().manual_seed(seed)
    first_neutral = 1 + len(POSITIVE) + len(NEGATIVE)
    ids, labels = [], []
    while len(ids) < n:
        k = int(torch.randint(1, 3, (1,), generator=g))
        words = torch.randint(1, first_neutral, (k,), generator=g).tolist()
        words += torch.randint(first_neutral, len(VOCAB), (length - k,), generator=g).tolist()
        order = torch.randperm(length, generator=g).tolist()
        words = [words[i] for i in order]
        score = sum((w <= len(POSITIVE)) - (len(POSITIVE) < w < first_neutral) for w in words)
        # Balanced reviews have no label; skip them.
        if score != 0:
            ids.append(words)
            labels.append(int(score > 0))
    return torch.tensor(ids), torch.tensor(labels)


class SentimentNet(nn.Module):
    """Embedding -> mean over words -> MLP. The embedding is named `embedding`,
    the name configure_interpretable_embedding_layer looks for by default."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.embedding = nn.Embedding(len(VOCAB), dim, padding_idx=PAD)
        self.fc1 = nn.Linear(dim, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 2)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.relu(self.fc1(self.embedding(ids).mean(1))))


def train_sentiment(seed: int = 0, steps: int = 150) -> dict[str, Any]:
    x, y = make_sentences(512, seed=seed)
    torch.manual_seed(seed)
    model = SentimentNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    with one_thread():
        for _ in range(steps):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x), y).backward()
            optimizer.step()
    model.eval()
    x_val, y_val = make_sentences(64, seed=seed + 1000)
    with torch.no_grad():
        accuracy = float((model(x_val).argmax(1) == y_val).float().mean())
    return {"model": model, "x_val": x_val, "y_val": y_val, "accuracy": accuracy}


def _text_html(records: list[Any]) -> tuple[str, str]:
    """HTML of captum's visualize_text, and which path produced it.

    visualize_text asserts that IPython is installed and calls IPython's
    `display`, which outside a notebook kernel prints to stdout. Without
    IPython the same table is assembled from the helpers visualize_text
    itself uses.
    """
    if missing("lib:IPython") is None:
        with contextlib.redirect_stdout(io.StringIO()):
            html = visualization.visualize_text(records)
        return html.data, "visualize_text"
    rows = [
        "<tr>"
        + visualization.format_classname(r.true_class)
        + visualization.format_classname(f"{r.pred_class} ({r.pred_prob:.2f})")
        + visualization.format_classname(r.attr_class)
        + visualization.format_classname(f"{r.attr_score:.2f}")
        + visualization.format_word_importances(r.raw_input_ids, r.word_attributions)
        + "</tr>"
        for r in records
    ]
    head = (
        "<tr><th>True Label</th><th>Predicted Label</th><th>Attribution Label</th>"
        "<th>Attribution Score</th><th>Word Importance</th></tr>"
    )
    return "<table>" + head + "".join(rows) + "</table>", "fallback (IPython not installed)"


def text_attribution(n_sentences: int = 4, n_steps: int = 50, seed: int = 0) -> dict[str, Any]:
    """Attribute a text classifier's decision to its words.

    Gradients cannot flow into integer token ids, so attribution happens in
    embedding space. The older way: `configure_interpretable_embedding_layer`
    swaps the embedding for a pass-through layer, you feed embeddings in, and
    `remove_interpretable_embedding_layer` must restore it afterwards. The
    modern way, LayerIntegratedGradients on the embedding layer, leaves the
    model alone; both give the same numbers. The baseline is a sentence of
    padding tokens from TokenReferenceBase. Summing over the embedding
    dimension gives one score per word.
    """
    t = train_sentiment(seed)
    model = t["model"]
    ids = t["x_val"][:n_sentences]
    reference = attr.TokenReferenceBase(reference_token_idx=PAD)
    # One reference sentence of the same length, repeated for the batch.
    ref_ids = reference.generate_reference(ids.shape[1], device=ids.device).expand_as(ids)
    with torch.no_grad():
        probs = model(ids).softmax(-1)
    targets = probs.argmax(-1)
    with quiet(), one_thread():
        layer_ig = attr.LayerIntegratedGradients(model, model.embedding)
        modern = layer_ig.attribute(ids, baselines=ref_ids, target=targets, n_steps=n_steps)
        interpretable = attr.configure_interpretable_embedding_layer(model, "embedding")
        try:
            # The model's embedding is now the pass-through wrapper.
            assert isinstance(model.embedding, attr.InterpretableEmbeddingBase)
            replaced_with = type(model.embedding).__name__
            emb = interpretable.indices_to_embeddings(ids)
            ref_emb = interpretable.indices_to_embeddings(ref_ids)
            classic = attr.IntegratedGradients(model).attribute(
                emb, baselines=ref_emb, target=targets, n_steps=n_steps
            )
        finally:
            # Without this the model keeps expecting embeddings, not ids.
            attr.remove_interpretable_embedding_layer(model, interpretable)
    per_word = modern.sum(-1).detach()
    records = [
        visualization.VisualizationDataRecord(
            # visualize_text colors each word by its normalised score.
            per_word[i] / per_word[i].abs().max(),
            float(probs[i].max()),
            ["negative", "positive"][int(targets[i])],
            ["negative", "positive"][int(t["y_val"][i])],
            ["negative", "positive"][int(targets[i])],
            float(per_word[i].sum()),
            [VOCAB[w] for w in ids[i]],
            0.0,
        )
        for i in range(len(ids))
    ]
    html, path = _text_html(records)
    return {
        "sentences": [[VOCAB[w] for w in row] for row in ids.tolist()],
        "per-word attribution": per_word,
        "same as configure_interpretable_embedding_layer": bool(
            torch.allclose(per_word, classic.sum(-1).detach(), atol=1e-5)
        ),
        "embedding while configured": replaced_with,
        "embedding after remove": type(model.embedding).__name__,
        "reference sentence": [VOCAB[w] for w in ref_ids[0].tolist()],
        "html": html,
        "rendered by": path,
        "validation accuracy": t["accuracy"],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(text_attribution())
