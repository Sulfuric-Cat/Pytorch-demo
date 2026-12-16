"""Figures for the torchao and ExecuTorch topics.

Same rules as `viz.common`: take plain data (tensors, numbers, lists), return a
matplotlib `Figure` (from `new_figure`) or diagram text. Never import marimo or the
ecosystem library itself here, so `torch_tour.viz` imports without the extras.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from matplotlib.figure import Figure

from torch_tour.viz.common import PALETTE, new_figure, to_numpy

__all__ = [
    "accuracy_race",
    "error_maps",
    "scorecard",
    "staircase",
    "tensor_panels",
]


def _short(name: str, width: int = 30) -> str:
    """Config names are long; wrap them at word boundaries for tick labels."""
    import textwrap

    return textwrap.fill(name, width, break_long_words=False)


def scorecard(
    rows: Sequence[Mapping[str, Any]],
    metrics: Sequence[tuple[str, str]] = (
        ("size kB", "state_dict size (kB)"),
        ("accuracy", "test accuracy"),
        ("CPU ms", "CPU latency (ms, median)"),
    ),
    name_key: str = "config",
    baseline: str | None = None,
    title: str = "",
) -> Figure:
    """One horizontal bar panel per metric, one bar per variant, the baseline in grey.

    Rows without a value for a metric (an unavailable config) are skipped, so
    every bar on the figure is a real measurement.
    """
    usable = [r for r in rows if all(isinstance(r.get(key), int | float) for key, _ in metrics)]
    names = [_short(str(r[name_key])) for r in usable]
    fig = new_figure(3.2 * len(metrics) + 2.6, 0.55 * len(usable) + 1.3)
    axes = fig.subplots(1, len(metrics), sharey=True, squeeze=False)[0]
    for ax, (key, label) in zip(axes, metrics, strict=True):
        values = [float(r[key]) for r in usable]
        colors = [
            PALETTE[7] if baseline is not None and r[name_key] == baseline else PALETTE[0]
            for r in usable
        ]
        bars = ax.barh(range(len(usable)), values, color=colors)
        texts = [f"{v:.3g}" for v in values]
        ax.bar_label(bars, labels=texts, fontsize=7, padding=2)
        ax.set_xlabel(label, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=0.25)
        if key == "accuracy" and values:
            # Accuracies differ in the second decimal: a zero-based axis hides that.
            low = min(values)
            ax.set_xlim(max(0.0, low - 0.1), 1.0)
    axes[0].set_yticks(range(len(usable)), names, fontsize=7)
    axes[0].invert_yaxis()
    if title:
        fig.suptitle(title, fontsize=10)
    return fig


def error_maps(
    reference: torch.Tensor,
    errors: Mapping[str, torch.Tensor],
    subtitles: Mapping[str, str] | None = None,
    reference_title: str = "|weight|",
) -> Figure:
    """The reference tensor, then one |error| map per variant on a shared color scale.

    A shared scale is the point: with one scale per panel every map would look
    equally bad, and the comparison between granularities would disappear.
    """
    names = list(errors)
    panels = len(names) + 1
    columns = min(3, panels)
    rows = math.ceil(panels / columns)
    fig = new_figure(3.3 * columns, 1.9 * rows + 0.3)
    axes = fig.subplots(rows, columns, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    ref = to_numpy(reference.abs())
    first = axes.flat[0]
    first.axis("on")
    image = first.imshow(ref, cmap="viridis", aspect="auto")
    first.set_title(reference_title, fontsize=8)
    fig.colorbar(image, ax=first, shrink=0.8)
    top = max(float(e.abs().max()) for e in errors.values()) if errors else 1.0
    for ax, name in zip(list(axes.flat)[1:], names, strict=False):
        ax.axis("on")
        shown = ax.imshow(
            to_numpy(errors[name].abs()), cmap="magma", vmin=0.0, vmax=top, aspect="auto"
        )
        sub = (subtitles or {}).get(name, "")
        ax.set_title(name + (f"\n{sub}" if sub else ""), fontsize=8)
        fig.colorbar(shown, ax=ax, shrink=0.8)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    return fig


def tensor_panels(
    tensors: Mapping[str, torch.Tensor], columns: int = 3, symmetric: bool = True
) -> Figure:
    """Several 1-D or 2-D tensors, each with its own color scale and colorbar.

    The parts of a quantized weight live on very different scales (codes in
    the hundreds, scales around 1e-3), so a shared scale would show most of
    them as one flat color. Signed data uses a diverging map centred on zero.
    """
    names = list(tensors)
    rows = math.ceil(len(names) / columns)
    fig = new_figure(3.3 * columns, 2.0 * rows + 0.2)
    axes = fig.subplots(rows, columns, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, name in zip(axes.flat, names, strict=False):
        t = tensors[name].detach().cpu().float()
        t = t.reshape(1, -1) if t.ndim <= 1 else t.reshape(-1, t.shape[-1])
        values = to_numpy(t)
        signed = symmetric and float(t.min()) < 0
        top = float(t.abs().max()) or 1.0
        ax.axis("on")
        image = ax.imshow(
            values,
            cmap="RdBu_r" if signed else "viridis",
            vmin=-top if signed else None,
            vmax=top if signed else None,
            aspect="auto",
            interpolation="nearest",
        )
        shape = "×".join(str(d) for d in tensors[name].shape)
        ax.set_title(f"{name}  [{shape}]", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        bar = fig.colorbar(image, ax=ax, shrink=0.8)
        bar.ax.tick_params(labelsize=7)
    return fig


def staircase(
    x: torch.Tensor,
    curves: Mapping[str, torch.Tensor],
    gradient: torch.Tensor | None = None,
    group_size: int | None = None,
) -> Figure:
    """Fake-quantized values against their inputs, with the gradient underneath.

    The diagonal is "no quantization"; each curve's distance from it is the
    rounding error. Dotted lines mark where a new group (new scale) begins.
    """
    xs = to_numpy(x)
    fig = new_figure(6.4, 4.6 if gradient is not None else 3.4)
    if gradient is not None:
        top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=(3, 1))
    else:
        top, bottom = fig.subplots(), None
    top.plot(xs, xs, color=PALETTE[7], linewidth=1, linestyle="--", label="input (identity)")
    for i, (name, ys) in enumerate(curves.items()):
        top.step(xs, to_numpy(ys), where="mid", color=PALETTE[i], linewidth=1.6, label=name)
    if group_size:
        for start in range(group_size, len(xs), group_size):
            for ax in (top, bottom):
                if ax is not None:
                    ax.axvline(xs[start], color=PALETTE[7], linewidth=0.6, linestyle=":")
    top.set_ylabel("value after fake quantization")
    top.legend(frameon=False, fontsize=8)
    top.grid(alpha=0.2)
    top.spines[["top", "right"]].set_visible(False)
    if bottom is not None:
        bottom.bar(xs, to_numpy(gradient), width=(xs[1] - xs[0]) * 0.8, color=PALETTE[2])
        bottom.set_ylabel("d out / d in", fontsize=8)
        bottom.set_xlabel("input value")
        bottom.set_ylim(0, 1.15)
        bottom.spines[["top", "right"]].set_visible(False)
    else:
        top.set_xlabel("input value")
    return fig


def accuracy_race(
    steps: Sequence[float],
    series: Mapping[str, Sequence[float]],
    constants: Mapping[str, float] | None = None,
    ylabel: str = "test accuracy",
    title: str = "",
) -> Figure:
    """Curves that change during training against horizontal reference lines.

    Used for QAT versus PTQ: the QAT accuracy climbs while the PTQ and float
    accuracies are fixed numbers measured once.
    """
    fig = new_figure(6.4, 3.4)
    ax = fig.subplots()
    for i, (name, values) in enumerate(series.items()):
        ax.plot(
            list(steps)[: len(values)], list(values), color=PALETTE[i], linewidth=1.8, label=name
        )
    styles = ("--", ":", "-.")
    for j, (name, value) in enumerate((constants or {}).items()):
        ax.axhline(
            value,
            color=PALETTE[(len(series) + j) % len(PALETTE)],
            linestyle=styles[j % len(styles)],
            linewidth=1.4,
            label=f"{name} ({value:.3f})",
        )
    ax.set_xlabel("fine-tuning step")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    if title:
        ax.set_title(title, fontsize=10)
    return fig
