"""Figures for the Captum and Opacus topics.

Same rules as `viz.common`: take plain data (tensors, numbers, lists), return a
matplotlib `Figure` (from `new_figure`) or diagram text. Never import marimo or the
ecosystem library itself here, so `torch_tour.viz` imports without the extras.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from matplotlib.figure import Figure

from torch_tour.viz.common import PALETTE, new_figure, to_numpy

__all__ = [
    "attribution_maps",
    "class_tree_mermaid",
    "grouped_bars",
    "histogram",
    "image_strip",
    "matrix",
    "multi_line",
    "privacy_utility",
    "ranked_bars",
    "token_bars",
    "token_matrix",
]

# Attributions are signed: blue pulls the score down, red pushes it up, and
# white is "no effect". A diverging map centred on zero keeps that reading.
SIGNED = "RdBu_r"


def _symmetric(data) -> float:
    peak = float(abs(data).max())
    return peak if peak > 0 else 1.0


def attribution_maps(
    maps: Mapping[str, torch.Tensor],
    image: torch.Tensor | None = None,
    columns: int = 5,
    shared_scale: bool = False,
    signed: Sequence[str] | None = None,
    panel: float = 1.9,
    categorical: Sequence[str] = (),
) -> Figure:
    """Attribution heatmaps side by side, optionally after the input image.

    Each panel gets its own symmetric color scale by default, because methods
    differ in magnitude by orders (saliency is a gradient, IG sums to an
    output difference). `shared_scale=True` puts all on one scale, which is
    right when the panels are comparable (the same method, different settings).
    `signed` lists the panels drawn with the diverging map; by default all are.
    Unsigned panels (images, absolute values) are drawn in grayscale, and
    `categorical` panels (feature masks: one integer id per group) in a
    qualitative colormap so that neighbouring groups look different.
    """
    panels: dict[str, torch.Tensor] = {}
    if image is not None:
        panels["input"] = image
    panels.update(maps)
    names = list(panels)
    columns = min(columns, len(names))
    rows = -(-len(names) // columns)
    fig = new_figure(panel * columns, panel * rows + 0.1)
    axes = fig.subplots(rows, columns, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    arrays = {n: to_numpy(panels[n].detach().float().squeeze()) for n in names}
    shared = max(
        (_symmetric(a) for n, a in arrays.items() if n != "input" and n not in categorical),
        default=1.0,
    )
    for ax, name in zip(axes.flat, names, strict=False):
        data = arrays[name]
        is_signed = name != "input" and (signed is None or name in signed)
        if name in categorical:
            ax.imshow(data % 20, cmap="tab20", vmin=0, vmax=19, interpolation="nearest")
        elif is_signed:
            peak = shared if shared_scale else _symmetric(data)
            ax.imshow(data, cmap=SIGNED, vmin=-peak, vmax=peak)
        else:
            ax.imshow(data, cmap="gray")
        ax.set_title(name, fontsize=8)
    return fig


def class_tree_mermaid(edges: Sequence[tuple[str, str]], highlight: Sequence[str] = ()) -> str:
    """A class hierarchy as a mermaid flowchart, base classes at the top."""
    lines = ["flowchart LR"]
    for child, parent in edges:
        lines.append(f"    {parent} --> {child}")
    for name in highlight:
        lines.append(f"    style {name} stroke:#D55E00,stroke-width:2px")
    return "\n".join(lines)


def multi_line(
    series: Mapping[str, Sequence[float]],
    x: Sequence[float],
    xlabel: str = "",
    ylabel: str = "",
    title: str = "",
    logx: bool = False,
    logy: bool = False,
    markers: bool = True,
    width: float = 6.0,
    height: float = 3.6,
) -> Figure:
    """Several curves over one x axis, with optional log scales and markers."""
    fig = new_figure(width, height)
    ax = fig.subplots()
    for i, (name, values) in enumerate(series.items()):
        ax.plot(
            list(x)[: len(values)],
            list(values),
            label=name,
            color=PALETTE[i % len(PALETTE)],
            marker="o" if markers else None,
            markersize=3,
            linewidth=1.6,
        )
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=8)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def grouped_bars(
    groups: Mapping[str, Mapping[str, float]],
    ylabel: str = "",
    title: str = "",
    logy: bool = False,
    width: float | None = None,
) -> Figure:
    """Bars grouped by category: {group: {series: value}}.

    Used for per-feature attributions of several methods, or for a metric of
    several methods under several settings.
    """
    group_names = list(groups)
    series = list(dict.fromkeys(s for g in groups.values() for s in g))
    fig = new_figure(width or max(4.5, 0.35 * len(group_names) * len(series) + 1.5), 3.4)
    ax = fig.subplots()
    bar = 0.8 / max(len(series), 1)
    for i, name in enumerate(series):
        xs = [g + (i - (len(series) - 1) / 2) * bar for g in range(len(group_names))]
        values = [float(groups[g].get(name, 0.0)) for g in group_names]
        ax.bar(xs, values, width=bar, label=name, color=PALETTE[i % len(PALETTE)])
    ax.set_xticks(range(len(group_names)), group_names, rotation=30, ha="right", fontsize=8)
    ax.axhline(0, color="black", linewidth=0.6)
    if logy:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=7, ncols=min(len(series), 4))
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def matrix(
    values: torch.Tensor,
    row_names: Sequence[str],
    col_names: Sequence[str],
    title: str = "",
    signed: bool = True,
    fmt: str = "{:.2f}",
) -> Figure:
    """A small labelled matrix with its values written in (correlations, influence scores)."""
    data = to_numpy(values.detach().float())
    rows, cols = data.shape
    fig = new_figure(1.6 + 0.75 * cols, 1.0 + 0.45 * rows)
    ax = fig.subplots()
    if signed:
        peak = _symmetric(data)
        image = ax.imshow(data, cmap=SIGNED, vmin=-peak, vmax=peak, aspect="auto")
    else:
        image = ax.imshow(data, cmap="viridis", aspect="auto")
    low, high = image.get_clim()
    for r in range(rows):
        for c in range(cols):
            value = data[r, c]
            share = (value - low) / (high - low) if high > low else 0.5
            dark = share > 0.8 or share < 0.2 if signed else share < 0.55
            ax.text(
                c,
                r,
                fmt.format(value),
                ha="center",
                va="center",
                fontsize=7,
                color="white" if dark else "black",
            )
    ax.set_xticks(range(cols), col_names, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(rows), row_names, fontsize=8)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def histogram(
    groups: Mapping[str, Sequence[float]],
    bins: int = 30,
    xlabel: str = "",
    title: str = "",
    vlines: Mapping[str, float] | None = None,
) -> Figure:
    """Overlaid histograms (batch sizes, gradient norms), with optional marker lines."""
    import numpy as np

    fig = new_figure(6.0, 3.2)
    ax = fig.subplots()
    # Shared bin edges, so groups are comparable and a constant group (all
    # clipped norms equal) still lands in one visible bar.
    everything = np.concatenate([np.asarray(list(v), dtype=float) for v in groups.values()])
    low, high = float(everything.min()), float(everything.max())
    if high - low < 1e-9:
        low, high = low - 0.5, high + 0.5
    edges = np.linspace(low, high, bins + 1)
    for i, (name, values) in enumerate(groups.items()):
        ax.hist(
            list(values),
            bins=edges,
            alpha=0.6,
            label=name,
            color=PALETTE[i % len(PALETTE)],
        )
    for i, (name, x) in enumerate((vlines or {}).items()):
        ax.axvline(x, color=PALETTE[(i + 3) % len(PALETTE)], linestyle="--", label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    ax.spines[["top", "right"]].set_visible(False)
    if len(groups) + len(vlines or {}) > 1:
        ax.legend(frameon=False, fontsize=8)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def image_strip(
    images: torch.Tensor,
    titles: Sequence[str] | None = None,
    columns: int = 8,
    value_range: tuple[float, float] | None = (0.0, 1.0),
    panel: float = 1.25,
) -> Figure:
    """Grayscale images (N, H, W) in a row, on one fixed value range.

    A fixed range (instead of per-image scaling) keeps a faint adversarial
    perturbation faint, so the eye judges what the model sees.
    """
    imgs = images.detach().float().cpu()
    if imgs.ndim == 4:
        imgs = imgs[:, 0]
    n = imgs.shape[0]
    columns = min(columns, n)
    rows = -(-n // columns)
    fig = new_figure(panel * columns, panel * rows + (0.25 if titles else 0.0))
    axes = fig.subplots(rows, columns, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    low, high = value_range if value_range else (None, None)
    for i in range(n):
        ax = axes.flat[i]
        ax.imshow(to_numpy(imgs[i]), cmap="gray", vmin=low, vmax=high)
        if titles:
            ax.set_title(str(titles[i]), fontsize=7)
    return fig


def token_bars(
    tokens: Sequence[str], values: Sequence[float], title: str = "", ylabel: str = "attribution"
) -> Figure:
    """One signed bar per token, colored by sign, token text under each bar."""
    fig = new_figure(max(4.0, 0.42 * len(tokens) + 1.2), 3.0)
    ax = fig.subplots()
    colors = [PALETTE[3] if v > 0 else PALETTE[0] for v in values]
    ax.bar(range(len(tokens)), list(values), color=colors)
    ax.set_xticks(range(len(tokens)), [repr(t)[1:-1] for t in tokens], fontsize=8)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def token_matrix(
    values: torch.Tensor,
    input_tokens: Sequence[str],
    output_tokens: Sequence[str],
    title: str = "",
) -> Figure:
    """Attribution of each generated token (rows) to each input token (columns)."""
    data = to_numpy(values.detach().float())
    rows, cols = data.shape
    fig = new_figure(max(4.0, 0.42 * cols + 1.6), max(1.8, 0.36 * rows + 1.2))
    ax = fig.subplots()
    peak = _symmetric(data)
    image = ax.imshow(data, cmap=SIGNED, vmin=-peak, vmax=peak, aspect="auto")
    ax.set_xticks(range(cols), [repr(t)[1:-1] for t in input_tokens], fontsize=8)
    ax.set_yticks(range(rows), [repr(t)[1:-1] for t in output_tokens], fontsize=8)
    ax.xaxis.tick_top()
    ax.set_xlabel("input token")
    ax.set_ylabel("generated token")
    fig.colorbar(image, ax=ax, shrink=0.8)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def ranked_bars(
    values: Sequence[float],
    highlight: Sequence[int] = (),
    ylabel: str = "",
    title: str = "",
    label: str = "highlighted",
) -> Figure:
    """Values sorted from largest to smallest, the highlighted indices in another color.

    Shows at a glance whether the highlighted items (mislabeled examples,
    say) sit at the top of a ranking.
    """
    order = sorted(range(len(values)), key=lambda i: -float(values[i]))
    marked = set(highlight)
    fig = new_figure(6.5, 3.0)
    ax = fig.subplots()
    colors = [PALETTE[3] if i in marked else PALETTE[7] for i in order]
    ax.bar(range(len(order)), [float(values[i]) for i in order], color=colors, width=1.0)
    ax.set_xlabel("rank")
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    if marked:
        from matplotlib.patches import Patch

        ax.legend(handles=[Patch(color=PALETTE[3], label=label)], frameon=False, fontsize=8)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def privacy_utility(
    epsilons: Sequence[float],
    accuracies: Sequence[float],
    labels: Sequence[str],
    references: Mapping[str, float] | None = None,
) -> Figure:
    """Accuracy against epsilon (log scale), one labelled point per run.

    Runs without a finite epsilon (plain SGD, clipping only) cannot sit on the
    x axis; they are drawn as horizontal reference lines instead.
    """
    fig = new_figure(6.0, 3.6)
    ax = fig.subplots()
    ax.plot(list(epsilons), list(accuracies), marker="o", color=PALETTE[0], linewidth=1.6)
    for x, y, text in zip(epsilons, accuracies, labels, strict=True):
        ax.annotate(text, (x, y), textcoords="offset points", xytext=(4, -10), fontsize=7)
    for i, (name, y) in enumerate((references or {}).items()):
        ax.axhline(y, color=PALETTE[(i + 1) % len(PALETTE)], linestyle="--", label=name)
    ax.set_xscale("log")
    ax.set_xlabel("epsilon (smaller = more private)")
    ax.set_ylabel("validation accuracy")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    if references:
        ax.legend(frameon=False, fontsize=8)
    return fig
