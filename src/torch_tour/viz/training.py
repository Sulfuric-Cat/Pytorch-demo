"""Figures for core/26 to core/31: optimizers, schedulers, training loops, AMP, data loading.

Same rules as `viz.common`: take plain data, return a matplotlib `Figure` (from
`new_figure`) or diagram text, never import marimo, never use pyplot state.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from matplotlib.figure import Figure

from torch_tour.viz.common import PALETTE, new_figure, to_numpy

__all__ = [
    "boundary_grid",
    "confusion_matrix",
    "curve_panels",
    "curves",
    "grouped_bars",
    "optimizer_paths",
    "signed_image_grid",
    "trajectory_2d",
]

# A handful of colors cannot tell sixteen optimizers apart. Each series therefore
# gets a color and a dash pattern; the pair is fixed by position, so a series
# keeps its look when others are hidden. The palette's yellow is left out: a thin
# yellow line on a white background is close to invisible.
_LINE_COLORS = [color for color in PALETTE if color != "#F0E442"]
_DASHES = ("-", "--", ":")


def _style(index: int) -> dict[str, Any]:
    return {
        "color": _LINE_COLORS[index % len(_LINE_COLORS)],
        "linestyle": _DASHES[(index // len(_LINE_COLORS)) % len(_DASHES)],
    }


def _clean(ax) -> None:
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def optimizer_paths(
    grid: Mapping[str, Any],
    runs: Mapping[str, Mapping[str, Any]],
    show: Sequence[str] | None = None,
    title: str = "",
) -> Figure:
    """Optimizer trajectories over the contour lines of a 2-D loss surface.

    `grid` has x (W), y (H) and z (H, W); each run has a `path` of shape (steps, 2).
    Every path starts at the same point (black dot) and ends at its own marker.
    """
    xs, ys, z = to_numpy(grid["x"]), to_numpy(grid["y"]), to_numpy(grid["z"])
    fig = new_figure(7.4, 4.4)
    ax = fig.subplots()
    if grid.get("log"):
        # Rosenbrock spans several orders of magnitude; evenly spaced levels
        # would put every contour line on the steep walls and none in the valley.
        import numpy as np

        levels = np.logspace(-0.5, np.log10(z.max()), 12)
    else:
        levels = 14
    ax.contour(xs, ys, z, levels=levels, colors="#888888", linewidths=0.6, alpha=0.7)
    names = list(runs)
    for index, name in enumerate(names):
        if show is not None and name not in show:
            continue
        path = to_numpy(runs[name]["path"])
        style = _style(index)
        ax.plot(path[:, 0], path[:, 1], linewidth=1.5, label=name, **style)
        ax.plot(path[-1, 0], path[-1, 1], marker="o", markersize=5, color=style["color"])
    if names:
        start = to_numpy(runs[names[0]]["path"])[0]
        ax.plot(start[0], start[1], marker="o", markersize=6, color="black", zorder=5)
    # Paths that overshoot must not rescale the picture: keep the surface's window.
    ax.set_xlim(float(xs.min()), float(xs.max()))
    ax.set_ylim(float(ys.min()), float(ys.max()))
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def curves(
    series: Mapping[str, Sequence[float]],
    x: Sequence[float] | None = None,
    show: Sequence[str] | None = None,
    xlabel: str = "step",
    ylabel: str = "",
    title: str = "",
    yscale: str = "linear",
    marks: Mapping[str, Sequence[float]] | None = None,
    width: float = 7.0,
    height: float = 3.6,
) -> Figure:
    """Like `line_chart`, for many series: color plus dash pattern, legend outside.

    `yscale` is "linear", "log" or "symlog" (log that tolerates zero and negative
    values). `marks` draws labeled vertical lines, for example where a phase starts.
    """
    fig = new_figure(width, height)
    ax = fig.subplots()
    for index, (name, values) in enumerate(series.items()):
        if show is not None and name not in show:
            continue
        values = list(values)
        xs = list(x)[: len(values)] if x is not None else range(len(values))
        ax.plot(xs, values, label=name, linewidth=1.6, **_style(index))
    for label, positions in (marks or {}).items():
        for i, position in enumerate(positions):
            ax.axvline(
                position,
                color="#555555",
                linewidth=0.8,
                linestyle=":",
                label=label if i == 0 else None,
            )
    if yscale == "symlog":
        ax.set_yscale("symlog", linthresh=1e-3)
    elif yscale != "linear":
        ax.set_yscale(yscale)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    _clean(ax)
    handles, _ = ax.get_legend_handles_labels()
    if len(handles) > 1:
        if len(handles) > 4:
            ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
        else:
            ax.legend(frameon=False, fontsize=8)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def curve_panels(
    panels: Mapping[str, Mapping[str, Sequence[float]]],
    x: Sequence[float] | None = None,
    xlabel: str = "step",
    columns: int = 2,
    log: Sequence[str] = (),
    sharex: bool = True,
    panel_height: float = 2.6,
) -> Figure:
    """Several small line charts, one titled panel per quantity.

    Quantities with different units (loss, accuracy, learning rate, momentum)
    get a panel each instead of sharing one chart with two y axes, which would
    invite comparing heights that mean nothing.
    """
    names = list(panels)
    columns = min(columns, len(names))
    rows = -(-len(names) // columns)
    fig = new_figure(4.2 * columns, panel_height * rows)
    axes = fig.subplots(rows, columns, squeeze=False, sharex=sharex)
    for ax in axes.flat:
        ax.axis("off")
    for ax, name in zip(axes.flat, names, strict=False):
        ax.axis("on")
        for index, (label, values) in enumerate(panels[name].items()):
            values = list(values)
            xs = list(x)[: len(values)] if x is not None else range(1, len(values) + 1)
            ax.plot(xs, values, label=label, linewidth=1.5, **_style(index))
        if name in log:
            ax.set_yscale("log")
        ax.set_title(name, fontsize=9)
        _clean(ax)
        ax.tick_params(labelsize=8)
        if len(panels[name]) > 1:
            ax.legend(frameon=False, fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel(xlabel, fontsize=8)
    return fig


def grouped_bars(
    groups: Mapping[str, Sequence[float]],
    labels: Sequence[str],
    ylabel: str = "",
    title: str = "",
    logy: bool = False,
) -> Figure:
    """Bars for several named series over the same categories (before/after counts)."""
    names = list(groups)
    n = len(labels)
    fig = new_figure(max(4.0, 0.55 * n * len(names) + 1.6), 3.2)
    ax = fig.subplots()
    # A little less than the full slot, so neighbouring bars keep a gap.
    slot = 0.8 / len(names)
    for index, name in enumerate(names):
        positions = [i - 0.4 + slot * (index + 0.5) for i in range(n)]
        ax.bar(
            positions,
            [float(v) for v in groups[name]],
            width=slot * 0.9,
            label=name,
            color=PALETTE[index % len(PALETTE)],
        )
    ax.set_xticks(range(n), [str(label) for label in labels], fontsize=8)
    ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")
    ax.spines[["top", "right"]].set_visible(False)
    if len(names) > 1:
        ax.legend(frameon=False, fontsize=8)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def trajectory_2d(
    paths: Mapping[str, torch.Tensor], title: str = "", xlabel: str = "", ylabel: str = ""
) -> Figure:
    """Paths in a plane (for example weight trajectories projected on two directions).

    Each path is drawn as a thin line with a dot at its last point; the first
    point of the first path is marked as the common start.
    """
    fig = new_figure(5.6, 4.2)
    ax = fig.subplots()
    for index, (name, path) in enumerate(paths.items()):
        points = to_numpy(path)
        style = _style(index)
        ax.plot(points[:, 0], points[:, 1], linewidth=1.0 if index == 0 else 1.8, **style)
        ax.plot(
            points[-1, 0], points[-1, 1], marker="o", markersize=6, color=style["color"], label=name
        )
    if paths:
        start = to_numpy(next(iter(paths.values())))[0]
        ax.plot(start[0], start[1], marker="x", markersize=7, color="black", label="start")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    _clean(ax)
    ax.legend(frameon=False, fontsize=8)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def boundary_grid(
    xs: torch.Tensor,
    ys: torch.Tensor,
    predicted: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    extra: tuple[torch.Tensor, torch.Tensor] | None = None,
    title: str = "",
) -> Figure:
    """Class regions from precomputed grid predictions, with the data on top.

    Unlike `viz.decision_boundary` this needs no model: a training demo can ship
    the predictions as plain data. `predicted` has shape (len(ys), len(xs)).
    `extra` is a second point set (validation data), drawn as hollow markers.
    """
    from matplotlib.colors import ListedColormap

    classes = int(max(int(predicted.max()), int(y.max()))) + 1
    cmap = ListedColormap(PALETTE[:classes])
    fig = new_figure(4.6, 3.9)
    ax = fig.subplots()
    ax.contourf(
        to_numpy(xs),
        to_numpy(ys),
        to_numpy(predicted),
        levels=[i - 0.5 for i in range(classes + 1)],
        cmap=cmap,
        alpha=0.25,
    )
    if extra is not None:
        ex, ey = extra
        colors = [PALETTE[int(label)] for label in ey.tolist()]
        ax.scatter(
            to_numpy(ex[:, 0]),
            to_numpy(ex[:, 1]),
            facecolors="none",
            edgecolors=colors,
            s=16,
            linewidths=0.9,
            label="validation",
        )
    ax.scatter(
        to_numpy(x[:, 0]),
        to_numpy(x[:, 1]),
        c=to_numpy(y),
        cmap=cmap,
        vmin=0,
        vmax=classes - 1,
        s=16,
        edgecolors="white",
        linewidths=0.3,
        label="train",
        zorder=3,
    )
    if extra is not None:
        ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def confusion_matrix(matrix: torch.Tensor, labels: Sequence[str], title: str = "") -> Figure:
    """Counts of (true class, predicted class). One hue, darker means more."""
    counts = to_numpy(matrix)
    n = len(labels)
    fig = new_figure(1.6 + 0.75 * n, 1.2 + 0.7 * n)
    ax = fig.subplots()
    ax.imshow(counts, cmap="Blues", vmin=0)
    half = counts.max() / 2 if counts.max() > 0 else 0.5
    for r in range(n):
        for c in range(n):
            ax.text(
                c,
                r,
                f"{int(counts[r, c])}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if counts[r, c] > half else "black",
            )
    ax.set_xticks(range(n), labels, fontsize=8)
    ax.set_yticks(range(n), labels, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def signed_image_grid(
    images: torch.Tensor,
    columns: int = 8,
    titles: Sequence[str] | None = None,
    shared_scale: bool = True,
) -> Figure:
    """Images whose sign matters (filters, gradients): blue negative, white zero, red positive.

    `viz.image_grid` rescales each image to 0..1, which hides where zero is.
    Here the color scale is symmetric around zero, and by default shared by all
    panels so that a faint filter looks faint.
    """
    imgs = images.detach().cpu().float()
    if imgs.ndim == 4:
        imgs = imgs[:, 0]
    n = imgs.shape[0]
    columns = min(columns, n)
    rows = -(-n // columns)
    fig = new_figure(1.2 * columns + 0.6, 1.2 * rows + (0.25 if titles else 0.1))
    axes = fig.subplots(rows, columns, squeeze=False)
    limit = float(imgs.abs().max()) or 1.0
    image = None
    for ax in axes.flat:
        ax.axis("off")
    for i in range(n):
        scale = limit if shared_scale else (float(imgs[i].abs().max()) or 1.0)
        image = axes.flat[i].imshow(imgs[i].numpy(), cmap="RdBu_r", vmin=-scale, vmax=scale)
        if titles:
            axes.flat[i].set_title(str(titles[i]), fontsize=7)
    if shared_scale and image is not None:
        fig.colorbar(image, ax=axes, shrink=0.8, fraction=0.04)
    return fig
