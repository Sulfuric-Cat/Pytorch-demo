"""Character-level attribution: perturbation versus gradients

From torch-tour captum/07, LLM attribution and stochastic gates. Runs on its own; needs captum, torch.

Generated from src/torch_tour/ecosystem/captum/t07_llm_gates.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import captum.attr as attr
import torch
from torch import nn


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(token_attribution())
