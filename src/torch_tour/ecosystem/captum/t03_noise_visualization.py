"""captum/03 · NoiseTunnel, baselines and visualization.

Raw gradient maps are noisy: a ReLU network's gradient jumps from pixel to
pixel. NoiseTunnel averages an attribution over noisy copies of the input
(SmoothGrad and its variants), which is often the cheapest way to a
readable map. Attributions also depend on the baseline they compare with,
which for text means choosing a reference token. Finally, Captum ships its
own plotting helpers for images, time series and text; this topic captures
their figures and HTML instead of letting them draw on pyplot's global state.

Docs: https://captum.ai/api/noise_tunnel.html
      https://captum.ai/api/utilities.html
      https://captum.ai/api/base_classes.html
      https://captum.ai/tutorials/IMDB_TorchText_Interpret
"""

from __future__ import annotations

import contextlib
import io
import random
from collections import Counter
from collections.abc import Iterator
from typing import Any

import torch
from matplotlib.figure import Figure
from torch import nn

from torch_tour.ecosystem.captum.t01_gradient_attribution import (
    BASELINES,
    baseline_for,
    one_thread,
    pick,
    quiet,
    train_shapes,
)
from torch_tour.env import missing, optional_import
from torch_tour.registry import Api, Topic, demo

attr = optional_import("captum.attr")
# captum.attr.visualization is an attribute of captum.attr, not an importable
# submodule; this is the module it points to.
visualization = optional_import("captum.attr._utils.visualization")

_UTILS = "https://captum.ai/api/utilities.html"

TOPIC = Topic(
    id="captum/03",
    title="NoiseTunnel, baselines and visualization",
    summary=(
        "NoiseTunnel's smoothgrad, smoothgrad_sq and vargrad over Saliency and Integrated "
        "Gradients, the effect of the baseline, ProductBaselines and TokenReferenceBase, "
        "interpretable embedding layers on a tiny sentiment model, and Captum's own "
        "visualization helpers for images, time series and text."
    ),
    requires=("lib:captum",),
    apis=(
        Api("captum.attr.NoiseTunnel"),
        Api("captum.attr.NoiseTunnel.attribute"),
        Api("captum.attr.NoiseTunnel.has_convergence_delta"),
        Api("captum.attr.ProductBaselines"),
        Api("captum.attr.TokenReferenceBase"),
        Api("captum.attr.TokenReferenceBase.generate_reference"),
        Api("captum.attr.InterpretableEmbeddingBase"),
        Api("captum.attr.InterpretableEmbeddingBase.indices_to_embeddings"),
        Api("captum.attr.configure_interpretable_embedding_layer"),
        Api("captum.attr.remove_interpretable_embedding_layer"),
        Api("captum.attr.LayerIntegratedGradients"),
        Api("captum.attr.visualization.visualize_image_attr"),
        Api("captum.attr.visualization.visualize_image_attr_multiple"),
        Api("captum.attr.visualization.visualize_timeseries_attr"),
        Api("captum.attr.visualization.visualize_text", url=_UTILS),
        Api("captum.attr.visualization.VisualizationDataRecord", url=_UTILS),
    ),
    docs=(
        "https://captum.ai/api/noise_tunnel.html",
        "https://captum.ai/api/utilities.html",
        "https://arxiv.org/abs/1706.03825",
        "https://distill.pub/2020/attribution-baselines/",
    ),
)

NT_TYPES = ("smoothgrad", "smoothgrad_sq", "vargrad")
IMAGE_METHODS = ("heat_map", "blended_heat_map", "masked_image", "alpha_scaling", "original_image")
SIGNS = ("all", "positive", "negative", "absolute_value")


@contextlib.contextmanager
def pyplot_untouched() -> Iterator[None]:
    """Close any pyplot figure that the enclosed code opens as a side effect.

    Some Captum helpers call `plt.subplots_adjust` or `plt.xlim` even when
    given their own figure, which silently creates a pyplot figure. Left
    open, it leaks memory and may pop up in a notebook later.
    """
    from matplotlib import pyplot as plt

    before = set(plt.get_fignums())
    try:
        yield
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)


@contextlib.contextmanager
def matplotlib_get_cmap_shim() -> Iterator[None]:
    """Give `matplotlib.cm` back the `get_cmap` that matplotlib 3.9 removed.

    captum 0.9.0's visualize_timeseries_attr still calls `cm.get_cmap`, which
    raises AttributeError on current matplotlib. The shim forwards to the
    `matplotlib.colormaps` registry and is removed again on exit.
    """
    import matplotlib
    from matplotlib import cm

    added = not hasattr(cm, "get_cmap")
    if added:
        cm.get_cmap = matplotlib.colormaps.get_cmap  # type: ignore[attr-defined]
    try:
        yield
    finally:
        if added:
            del cm.get_cmap


# ---------------------------------------------------------------------------
# NoiseTunnel and image baselines
# ---------------------------------------------------------------------------


@demo("NoiseTunnel: smoothgrad, smoothgrad_sq and vargrad")
def noise_tunnel(
    index: int = 0,
    base: str = "Saliency",
    nt_samples: int = 20,
    stdevs: float = 0.2,
    seed: int = 0,
) -> dict[str, Any]:
    """Wrap an attribution method and average it over noisy copies of the input.

    smoothgrad averages the attributions, smoothgrad_sq averages their
    squares (always positive, sharper), and vargrad takes their variance (a
    map of where the explanation is unstable). `stdevs` is the noise standard
    deviation in input units; these images are in [0, 1], so 0.2 is strong.
    `nt_samples_batch_size` runs the noisy copies in chunks to bound memory.
    """
    trained = train_shapes(seed=seed)
    model = trained["model"]
    image, cls, facts = pick(trained, index)
    method = {
        "Saliency": attr.Saliency,
        "IntegratedGradients": attr.IntegratedGradients,
        "InputXGradient": attr.InputXGradient,
    }[base](model)
    maps = {}
    with quiet(), one_thread():
        maps[f"{base} (no noise)"] = method.attribute(image.clone(), target=cls).detach()[0, 0]
        tunnel = attr.NoiseTunnel(method)
        for nt_type in NT_TYPES:
            # The noise comes from the global generator; seeding it per type
            # gives every variant the same noisy copies.
            torch.manual_seed(seed)
            maps[nt_type] = tunnel.attribute(
                image.clone(),
                nt_type=nt_type,
                nt_samples=nt_samples,
                stdevs=stdevs,
                nt_samples_batch_size=10,
                target=cls,
            ).detach()[0, 0]
    return {
        "image": image[0, 0],
        "maps": maps,
        # NoiseTunnel can return a delta only if the wrapped method has one.
        "has_convergence_delta()": tunnel.has_convergence_delta(),
        **facts,
    }


@demo("The same method, different baselines")
def baseline_gallery(index: int = 0, n_steps: int = 32, seed: int = 0) -> dict[str, Any]:
    """Integrated Gradients of one image against each baseline of captum/01.

    The baseline is the "absence of signal" the input is compared with. A
    black image says "the bar's pixels matter"; a blurred copy says "the
    sharp edges matter"; uniform noise adds its own texture to the map. There
    is no neutral choice, only a question you choose to ask.
    """
    trained = train_shapes(seed=seed)
    image, cls, facts = pick(trained, index)
    ig = attr.IntegratedGradients(trained["model"])
    maps, rows = {}, []
    with quiet(), one_thread():
        for kind in BASELINES:
            reference = baseline_for(image, kind, seed)
            result, delta = ig.attribute(
                image,
                baselines=reference,
                target=cls,
                n_steps=n_steps,
                return_convergence_delta=True,
            )
            maps[kind] = result.detach()[0, 0]
            # F(baseline) is the starting point of the path: whatever the
            # model already gives the baseline is not attributed to any pixel.
            with torch.no_grad():
                score = float(trained["model"](reference)[0, cls])
            rows.append(
                {
                    "baseline": kind,
                    "F(baseline)": score,
                    "sum of attributions": float(result.sum()),
                    "delta": float(delta),
                }
            )
    return {"image": image[0, 0], "maps": maps, "rows": rows, **facts}


@demo("ProductBaselines: sample baselines from a Cartesian product")
def product_baselines(n_draws: int = 600, seed: int = 0) -> dict[str, Any]:
    """Draw baseline combinations, as LLMAttribution does for template inputs.

    Each feature has a list of plausible replacement values; a tuple key ties
    features that must change together (a city and its country). Every call
    returns one random combination, so averaging over draws (`num_trials` in
    LLMAttribution) marginalises over the baselines. captum/07 uses it.
    """
    baselines = attr.ProductBaselines(
        {
            "name": ["Alice", "Bob", "Chen"],
            ("city", "country"): [("Paris", "France"), ("Lima", "Peru")],
        }
    )
    # ProductBaselines draws with Python's global `random` module; its state
    # is saved and restored so the demo leaves other code's randomness alone.
    state = random.getstate()
    try:
        random.seed(seed)
        draws = [baselines() for _ in range(n_draws)]
    finally:
        random.setstate(state)
    combos = Counter(f"{d['name']} / {d['city']} / {d['country']}" for d in draws)
    return {
        "first draw": draws[0],
        "combinations": dict(sorted(combos.items())),
        "distinct combinations": len(combos),
        "expected": 3 * 2,
    }


# ---------------------------------------------------------------------------
# A tiny text model: interpretable embeddings and reference tokens
# ---------------------------------------------------------------------------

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


@demo("Interpretable embeddings and reference tokens on a sentiment model")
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


# ---------------------------------------------------------------------------
# Captum's visualization helpers
# ---------------------------------------------------------------------------


@demo("visualize_image_attr and visualize_image_attr_multiple")
def image_visualization(
    index: int = 0, method: str = "blended_heat_map", sign: str = "all", seed: int = 0
) -> dict[str, Any]:
    """Captum's image plots, drawn on figures this demo owns.

    `use_pyplot=False` makes Captum build a plain matplotlib Figure instead of
    a pyplot one, so nothing is registered globally and nothing is shown;
    the figure is returned like any other result. The helpers want images as
    (H, W, C) arrays; a grayscale image is repeated to three channels because
    alpha_scaling appends an alpha channel and needs RGB to start from.
    """
    trained = train_shapes(seed=seed)
    image, cls, facts = pick(trained, index)
    with quiet(), one_thread():
        attribution = attr.IntegratedGradients(trained["model"]).attribute(image, target=cls)
    attr_hwc = attribution[0].permute(1, 2, 0).detach().numpy()
    image_hwc = image[0].repeat(3, 1, 1).permute(1, 2, 0).numpy()
    with pyplot_untouched():
        try:
            single, _ = visualization.visualize_image_attr(
                attr_hwc,
                image_hwc,
                method=method,
                sign=sign,
                show_colorbar=True,
                title=f"{method}, sign={sign}",
                use_pyplot=False,
                fig_size=(3.6, 3.6),
            )
            refused = ""
        except AssertionError as err:
            # masked_image and alpha_scaling use the attribution as a mask
            # or opacity, which cannot be negative: Captum refuses sign="all".
            single, refused = None, str(err)
        multiple, _ = visualization.visualize_image_attr_multiple(
            attr_hwc,
            image_hwc,
            methods=["original_image", "heat_map", "heat_map", "masked_image", "alpha_scaling"],
            signs=["all", "positive", "negative", "positive", "absolute_value"],
            titles=["image", "positive", "negative", "masked", "alpha scaled"],
            use_pyplot=False,
            fig_size=(12, 2.8),
        )
    return {"figure": single, "refused": refused, "multiple": multiple, **facts}


def _bump_signals(n: int, length: int = 64, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Two-channel noise with a bump in one channel; the label says which."""
    g = torch.Generator().manual_seed(seed)
    x = 0.3 * torch.randn(n, 2, length, generator=g)
    y = torch.randint(0, 2, (n,), generator=g)
    t = torch.arange(length).float()
    for i in range(n):
        centre = float(torch.randint(10, length - 10, (1,), generator=g))
        x[i, int(y[i])] += 2 * torch.exp(-((t - centre) ** 2) / 8)
    return x, y


@demo("visualize_timeseries_attr on a bump detector")
def timeseries_visualization(
    method: str = "overlay_individual", index: int = 0, seed: int = 0
) -> dict[str, Any]:
    """Which time steps decide which channel has the bump?

    A small 1-D CNN learns to tell the channels apart; Integrated Gradients
    then highlights the bump. visualize_timeseries_attr draws the signal and
    shades each time step by its attribution: one panel per channel
    (overlay_individual), all channels in one panel (overlay_combined), or a
    line colored by attribution (colored_graph).
    """
    x, y = _bump_signals(256, seed=seed)
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Conv1d(2, 8, 7, padding=3),
        nn.ReLU(),
        nn.AdaptiveMaxPool1d(1),
        nn.Flatten(),
        nn.Linear(8, 2),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    with one_thread():
        for _ in range(60):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x), y).backward()
            optimizer.step()
        model.eval()
        x_val, y_val = _bump_signals(64, seed=seed + 1000)
        with torch.no_grad():
            accuracy = float((model(x_val).argmax(1) == y_val).float().mean())
        signal = x_val[index : index + 1]
        with quiet():
            attribution = attr.IntegratedGradients(model).attribute(
                signal, target=int(y_val[index])
            )
    figure = Figure(figsize=(7, 3.4))
    # One panel per channel, except overlay_combined which draws all in one.
    combined = method == "overlay_combined"
    axes = figure.subplots() if combined else figure.subplots(2, 1, sharex=True)
    with pyplot_untouched(), matplotlib_get_cmap_shim():
        visualization.visualize_timeseries_attr(
            # Channels first here; channels_last=False tells Captum so.
            attribution[0].detach().numpy(),
            signal[0].numpy(),
            method=method,
            sign="absolute_value",
            channels_last=False,
            channel_labels=["channel 0", "channel 1"],
            plt_fig_axis=(figure, axes),
            use_pyplot=False,
            show_colorbar=False,
        )
    # Captum sets the x limits with pyplot's plt.xlim, which lands on a
    # throwaway pyplot figure, not on ours; set them where they belong.
    first = axes if combined else axes[0]
    first.set_xlim(0, signal.shape[-1] - 1)
    return {
        "figure": figure,
        "true channel": int(y_val[index]),
        "attribution per channel (sum |.|)": attribution[0].abs().sum(-1).tolist(),
        "validation accuracy": accuracy,
    }
