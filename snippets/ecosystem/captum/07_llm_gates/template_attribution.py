"""LLMAttribution over template segments: name or city?

From torch-tour captum/07, LLM attribution and stochastic gates. Runs on its own; needs captum, torch.

Generated from src/torch_tour/ecosystem/captum/t07_llm_gates.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.metadata
import importlib.util
import os
import platform
import random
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


NAMES = ("anna", "bob", "chen", "dina")


CITIES = ("paris", "rome", "tokyo", "lima")


FOODS = ("crepes", "pasta", "sushi", "ceviche")


# "^" starts every prompt (a BOS token), "$" pads; the rest are characters.
CHARS = "^$ abcdefghijklmnopqrstuvwxyz."


BOS, PAD = 0, 1


TEMPLATE = "{} went to {} and ate"


class CharTokenizer:
    """The subset of a Hugging Face tokenizer that Captum's LLM classes call.

    Captum reads its expectations from a `TokenizerLike` protocol: `encode`
    (optionally adding special tokens and returning a tensor), `decode`,
    conversion between ids and token strings, and `__call__` returning a
    mapping with `input_ids` and character `offset_mapping`, which Captum
    uses to print readable output tokens.
    """

    def encode(
        self, text: str, add_special_tokens: bool = True, return_tensors: str | None = None
    ) -> list[int] | torch.Tensor:
        ids = ([BOS] if add_special_tokens else []) + [CHARS.index(c) for c in text]
        return torch.tensor([ids]) if return_tensors == "pt" else ids

    def decode(self, token_ids: torch.Tensor | list[int] | int) -> str:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.flatten().tolist()
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        return "".join(CHARS[i] for i in token_ids if i not in (BOS, PAD))

    def convert_ids_to_tokens(self, token_ids: list[int] | int) -> list[str] | str:
        if isinstance(token_ids, int):
            return CHARS[token_ids]
        return [CHARS[i] for i in token_ids]

    def convert_tokens_to_ids(self, tokens: list[str] | str) -> list[int] | int:
        if isinstance(tokens, str):
            return CHARS.index(tokens)
        return [CHARS.index(t) for t in tokens]

    def __call__(
        self, text: str, add_special_tokens: bool = True, return_offsets_mapping: bool = False
    ) -> dict[str, Any]:
        ids = self.encode(text, add_special_tokens)
        out: dict[str, Any] = {"input_ids": ids}
        if return_offsets_mapping:
            # One character per token; the BOS token covers no text.
            out["offset_mapping"] = ([(0, 0)] if add_special_tokens else []) + [
                (i, i + 1) for i in range(len(text))
            ]
        return out


@dataclass
class LMOutput:
    """What Captum reads from a causal LM's forward: `.logits` (batch, seq, vocab)."""

    logits: torch.Tensor


class CharLM(nn.Module):
    """Embedding -> GRU -> linear head over the characters.

    `forward` accepts the keyword arguments of a Hugging Face causal LM
    (input_ids, attention_mask, use_cache) and returns an object with
    `.logits`, which is all LLMAttribution needs when given an explicit target
    and `use_cached_outputs=False`. The embedding is a named module, so
    LayerIntegratedGradients can attach to it.
    """

    def __init__(self, hidden: int = 64) -> None:
        super().__init__()
        self.embedding = nn.Embedding(len(CHARS), 16)
        self.gru = nn.GRU(16, hidden, batch_first=True)
        self.head = nn.Linear(hidden, len(CHARS))

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs: Any
    ) -> LMOutput:
        hidden, _ = self.gru(self.embedding(input_ids))
        return LMOutput(self.head(hidden))


def train_char_lm(steps: int = 100, seed: int = 0) -> dict[str, Any]:
    """Train CharLM on the 16 sentences "<name> went to <city> and ate <food>."."""
    tokenizer = CharTokenizer()
    sentences = [
        f"{name} went to {city} and ate {food}."
        for name in NAMES
        for city, food in zip(CITIES, FOODS, strict=True)
    ]
    encoded = [tokenizer.encode(s) for s in sentences]
    ids = torch.full((len(encoded), max(map(len, encoded))), PAD)
    for i, e in enumerate(encoded):
        ids[i, : len(e)] = torch.tensor(e)
    torch.manual_seed(seed)
    model = CharLM()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    with one_thread():
        for _ in range(steps):
            optimizer.zero_grad()
            logits = model(ids[:, :-1]).logits
            # Predict each next character; padding positions do not count.
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, len(CHARS)), ids[:, 1:].reshape(-1), ignore_index=PAD
            )
            loss.backward()
            optimizer.step()
    model.eval()
    correct = sum(
        complete(model, tokenizer, TEMPLATE.format(n, c)).strip() == f
        for n in NAMES
        for c, f in zip(CITIES, FOODS, strict=True)
    )
    return {"model": model, "tokenizer": tokenizer, "loss": loss.item(), "correct": correct}


@torch.no_grad()
def complete(model: CharLM, tokenizer: CharTokenizer, prompt: str, max_new: int = 10) -> str:
    """Greedy continuation of `prompt` up to the full stop."""
    ids = tokenizer.encode(prompt, return_tensors="pt")
    text = ""
    for _ in range(max_new):
        nxt = int(model(ids).logits[0, -1].argmax())
        if CHARS[nxt] == ".":
            break
        text += CHARS[nxt]
        ids = torch.cat([ids, torch.tensor([[nxt]])], dim=1)
    return text


@contextlib.contextmanager
def _pyplot_untouched() -> Iterator[None]:
    """LLMAttributionResult plots with pyplot; close what it opens, keep the Figure objects."""
    from matplotlib import pyplot as plt

    before = set(plt.get_fignums())
    try:
        yield
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)


def template_attribution(
    name: str = "bob",
    city: str = "tokyo",
    method: str = "FeatureAblation",
    baseline: str = "other names and cities",
    num_trials: int = 4,
    seed: int = 0,
) -> dict[str, Any]:
    """Attribute the model's answer to the two template slots, name and city.

    TextTemplateInput turns the prompt into two interpretable features; a
    perturbation replaces a slot by its baseline. The empty string is the
    default baseline, but a sentence with a hole is far from anything the
    model saw. ProductBaselines instead draws a replacement from realistic
    values each trial, and `num_trials` averages over draws. The attribution
    target is the log-probability of the answer: total (seq_attr) and per
    generated token (token_attr; Lime and KernelShap only give the total).
    """
    if method in ("Lime", "KernelShap") and missing("lib:sklearn") is not None:
        raise Unavailable(
            "Lime and KernelShap fit their default surrogate with scikit-learn, which is "
            "not installed.",
            "Install scikit-learn, or pick FeatureAblation or a Shapley method.",
        )
    lm = train_char_lm(seed=seed)
    model, tokenizer = lm["model"], lm["tokenizer"]
    prompt = TEMPLATE.format(name, city)
    # The continuation starts with the space before the food.
    answer = complete(model, tokenizer, prompt)
    if baseline == "empty string":
        baselines = None
    else:
        baselines = attr.ProductBaselines(
            {
                "name": [n for n in NAMES if n != name],
                "city": [c for c in CITIES if c != city],
            }
        )
    inp = attr.TextTemplateInput(
        TEMPLATE.replace("{}", "{name}", 1).replace("{}", "{city}", 1),
        values={"name": name, "city": city},
        baselines=baselines,
    )
    method_cls = getattr(attr, method)
    llm_attr = attr.LLMAttribution(method_cls(model), tokenizer)
    extra = {"n_samples": 12} if method in ("ShapleyValueSampling", "Lime", "KernelShap") else {}
    with quiet(), one_thread():
        # ProductBaselines and the sampling methods draw from Python's and
        # torch's global generators; both are seeded here and restored.
        state = random.getstate()
        try:
            random.seed(seed)
            torch.manual_seed(seed)
            start = time.perf_counter()
            result = llm_attr.attribute(
                inp,
                target=answer,
                num_trials=num_trials,
                # The tiny model has no Hugging Face KV cache to reuse.
                use_cached_outputs=False,
                **extra,
            )
            seconds = time.perf_counter() - start
            # The same attribution with one forward pass over prompt + answer.
            one_pass = llm_attr.attribute(
                inp,
                target=answer,
                num_trials=1,
                use_cached_outputs=False,
                forward_in_tokens=False,
                **extra,
            )
            # With ProductBaselines each call draws a new replacement city.
            city_removed = inp.to_model_input(torch.tensor([[1, 0]]))
        finally:
            random.setstate(state)
    with _pyplot_untouched():
        seq_fig, _ = result.plot_seq_attr(show=False)
        token_fig = result.plot_token_attr(show=False)[0] if result.token_attr is not None else None
    return {
        "prompt": prompt,
        "answer": answer,
        "features": inp.values,
        "interpretable tensor": inp.to_tensor(),
        "prompt with the city removed": city_removed,
        "seq_attr": dict(zip(result.input_tokens, result.seq_attr.tolist(), strict=True)),
        "token_attr": result.token_attr,
        "output tokens": result.output_tokens,
        "one-pass seq_attr (trial 1)": one_pass.seq_attr.tolist(),
        "seconds": seconds,
        "seq figure": seq_fig,
        "token figure": token_fig,
        "model completes all 16 sentences": f"{lm['correct']} of 16",
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(template_attribution())
