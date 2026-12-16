"""captum/07 · LLM attribution and stochastic gates.

Captum's LLM classes explain a language model's continuation of a prompt:
which parts of the prompt made the model write this answer? They wrap the
perturbation and gradient methods of the earlier topics, measured on the
log-probability of the target text. To run offline in a second, this topic
trains a tiny character-level language model on sentences where the food
someone ate is decided by the city they went to, never by their name, so a
correct attribution is known in advance. Stochastic gates are a different
tool: learnable on/off switches per input feature with a sparsity penalty,
which learn which features a model needs.

Docs: https://captum.ai/api/llm_attr.html
      https://captum.ai/api/module.html
      https://captum.ai/tutorials/Llama2_LLM_Attribution
"""

from __future__ import annotations

import contextlib
import random
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from torch_tour.ecosystem.captum.t01_gradient_attribution import one_thread, quiet
from torch_tour.env import Unavailable, missing, optional_import
from torch_tour.registry import Api, Topic, demo

attr = optional_import("captum.attr")
gates_module = optional_import("captum.module")

TOPIC = Topic(
    id="captum/07",
    title="LLM attribution and stochastic gates",
    summary=(
        "LLMAttribution (FeatureAblation, Shapley, Lime, KernelShap) and LLMGradientAttribution "
        "(layer integrated gradients) on a tiny character-level language model trained in the "
        "demo, with TextTemplateInput, TextTokenInput and ProductBaselines, the plots of "
        "LLMAttributionResult, a real Hugging Face model behind a download toggle, and "
        "BinaryConcreteStochasticGates and GaussianStochasticGates learning a sparse mask."
    ),
    requires=("lib:captum",),
    apis=(
        Api("captum.attr.LLMAttribution"),
        Api("captum.attr.LLMAttribution.attribute"),
        Api("captum.attr.LLMGradientAttribution"),
        Api("captum.attr.LLMGradientAttribution.attribute"),
        Api("captum.attr.TextTemplateInput"),
        Api("captum.attr.TextTemplateInput.to_model_input"),
        Api("captum.attr.TextTemplateInput.to_tensor"),
        Api("captum.attr.TextTokenInput"),
        Api("captum.attr.InterpretableInput"),
        Api("captum.attr.LLMAttributionResult"),
        Api("captum.attr.LLMAttributionResult.plot_token_attr"),
        Api("captum.attr.LLMAttributionResult.plot_seq_attr"),
        Api("captum.attr.ProductBaselines"),
        Api("captum.module.BinaryConcreteStochasticGates"),
        Api("captum.module.GaussianStochasticGates"),
        Api("captum.module.BinaryConcreteStochasticGates.forward"),
        Api("captum.module.BinaryConcreteStochasticGates.get_gate_values"),
        Api("captum.module.BinaryConcreteStochasticGates.get_gate_active_probs"),
    ),
    docs=(
        "https://captum.ai/api/llm_attr.html",
        "https://captum.ai/api/module.html",
        "https://arxiv.org/abs/2312.05491",
        "https://arxiv.org/abs/1712.01312",
    ),
)

# ---------------------------------------------------------------------------
# A tiny character-level language model that follows Captum's interface
# ---------------------------------------------------------------------------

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


PERTURBATION_METHODS = (
    "FeatureAblation",
    "ShapleyValues",
    "ShapleyValueSampling",
    "Lime",
    "KernelShap",
)
BASELINE_CHOICES = ("other names and cities", "empty string")


@demo("LLMAttribution over template segments: name or city?")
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


@demo("Character-level attribution: perturbation versus gradients")
def token_attribution(name: str = "chen", city: str = "lima", seed: int = 0) -> dict[str, Any]:
    """Attribute the answer to every prompt character, two ways.

    TextTokenInput makes each token (here: each character) a feature;
    `skip_tokens` keeps the BOS token out, and the baseline token is a space.
    LLMAttribution with FeatureAblation replaces one character at a time;
    LLMGradientAttribution runs LayerIntegratedGradients on the embedding
    layer for every generated token and sums over the embedding dimension.
    """
    lm = train_char_lm(seed=seed)
    model, tokenizer = lm["model"], lm["tokenizer"]
    prompt = TEMPLATE.format(name, city)
    # The continuation starts with the space before the food.
    answer = complete(model, tokenizer, prompt)
    inp = attr.TextTokenInput(prompt, tokenizer, baselines=" ", skip_tokens=["^"])
    with quiet(), one_thread():
        ablation = attr.LLMAttribution(attr.FeatureAblation(model), tokenizer).attribute(
            inp, target=answer, use_cached_outputs=False
        )
        gradient = attr.LLMGradientAttribution(
            attr.LayerIntegratedGradients(model, model.embedding), tokenizer
        ).attribute(inp, target=answer, n_steps=16)
    with _pyplot_untouched():
        figure = gradient.plot_token_attr(show=False)[0]
    city_start = prompt.index(city)
    city_span = slice(city_start, city_start + len(city))
    name_span = slice(0, len(name))
    summary = {}
    for label, result in (("FeatureAblation", ablation), ("LayerIntegratedGradients", gradient)):
        values = result.seq_attr
        summary[label] = {
            "name characters": float(values[name_span].abs().sum()),
            "city characters": float(values[city_span].abs().sum()),
        }
    return {
        "prompt": prompt,
        "answer": answer,
        "input tokens": ablation.input_tokens,
        "output tokens": ablation.output_tokens,
        "ablation seq_attr": ablation.seq_attr,
        "gradient seq_attr": gradient.seq_attr,
        "gradient token_attr": gradient.token_attr,
        "|attribution| by part": summary,
        "token figure": figure,
        "is an InterpretableInput": isinstance(inp, attr.InterpretableInput),
    }


@demo("A real Hugging Face model (download)", requires=("lib:transformers",))
def pretrained_llm(
    download: bool = False,
    model_name: str = "HuggingFaceTB/SmolLM2-135M",
    prompt_name: str = "Dave",
    prompt_city: str = "Paris",
) -> dict[str, Any]:
    """The same LLMAttribution call on a real causal language model.

    Needs the `transformers` package and downloads about 270 MB of weights
    into the Hugging Face cache. A real tokenizer splits words into
    sub-word tokens, which is why TextTemplateInput (attributing to whole
    template slots) reads better than per-token attribution.
    """
    if not download:
        raise Unavailable(
            f"download=False: this demo would download {model_name} (about 270 MB) into the "
            "Hugging Face cache.",
            "Switch the download on to fetch it and run the attribution.",
        )
    transformers = optional_import("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
    model = transformers.AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    inp = attr.TextTemplateInput(
        "{} lives in {}, a city in the country of",
        values=[prompt_name, prompt_city],
        baselines=["Sarah", "Seattle"],
    )
    # Generation with the model's own generate(); the default arguments
    # (greedy, 25 new tokens) are what LLMAttribution uses when target is None.
    with torch.no_grad(), quiet():
        result = attr.LLMAttribution(attr.FeatureAblation(model), tokenizer).attribute(
            inp, gen_args={"max_new_tokens": 3, "do_sample": False}
        )
    with _pyplot_untouched():
        figure = result.plot_token_attr(show=False)[0]
    return {
        "input tokens": result.input_tokens,
        "output tokens": result.output_tokens,
        "seq_attr": result.seq_attr.tolist(),
        "token figure": figure,
    }


# ---------------------------------------------------------------------------
# Stochastic gates
# ---------------------------------------------------------------------------


@dataclass
class GateStep:
    """One optimizer step of the gated regression."""

    step: int
    loss: float
    mse: float
    l0: float  # the gates' regularisation term (expected number of open gates, weighted)
    gate_values: torch.Tensor  # deterministic gate values, clamped to [0, 1]
    active_probs: torch.Tensor  # probability that each gate is open


INFORMATIVE = (1, 4, 7)


@demo("Stochastic gates learn a sparse feature mask", slow=True, fast={"steps": 30})
def learn_gates(
    gate_type: str = "BinaryConcrete",
    reg_weight: float = 0.02,
    steps: int = 300,
    grouped: bool = False,
    seed: int = 0,
    writer: SummaryWriter | None = None,
) -> Iterator[GateStep]:
    """Learn which of ten input features a linear regression needs.

    Only features 1, 4 and 7 influence the target. Each gate multiplies its
    feature by a random value in [0, 1] whose distribution is learned; the
    regularisation returned by the gates' forward is the expected number of
    open gates (an L0 penalty) times `reg_weight`. Gates of useless features
    close because closing them costs nothing. With `grouped=True` a `mask`
    ties features into pairs that share one gate.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(512, 10, generator=g)
    weights = torch.zeros(10)
    weights[list(INFORMATIVE)] = torch.tensor([2.0, -1.5, 1.0])
    y = x @ weights + 0.1 * torch.randn(512, generator=g)
    # Pairs (0,1), (2,3), ... share a gate: 5 gates for 10 features.
    mask = torch.arange(10) // 2 if grouped else None
    n_gates = 5 if grouped else 10
    torch.manual_seed(seed)
    if gate_type == "BinaryConcrete":
        gates = gates_module.BinaryConcreteStochasticGates(
            n_gates, mask=mask, reg_weight=reg_weight
        )
    elif gate_type == "Gaussian":
        gates = gates_module.GaussianStochasticGates(n_gates, mask=mask, reg_weight=reg_weight)
    else:
        raise ValueError(f"unknown gate type {gate_type!r}")
    linear = nn.Linear(10, 1)
    optimizer = torch.optim.Adam([*gates.parameters(), *linear.parameters()], lr=0.05)
    for step in range(1, steps + 1):
        with one_thread():
            optimizer.zero_grad()
            # In training mode the gates sample; forward returns the gated
            # input and the regularisation term to add to the loss.
            gated, reg = gates(x)
            mse = nn.functional.mse_loss(linear(gated).squeeze(-1), y)
            loss = mse + reg
            loss.backward()
            optimizer.step()
        record = GateStep(
            step=step,
            loss=loss.item(),
            mse=mse.item(),
            l0=reg.item(),
            gate_values=gates.get_gate_values().detach(),
            active_probs=gates.get_gate_active_probs().detach(),
        )
        if writer is not None:
            writer.add_scalar("train/loss", record.loss, step)
            writer.add_scalar("train/mse", record.mse, step)
            writer.add_scalar("train/l0", record.l0, step)
            writer.add_scalar("gates/open", float((record.gate_values > 0.5).sum()), step)
        yield record
    if writer is not None:
        writer.flush()
