"""Figures for core/07 to core/13: random numbers, distributions, complex, sparse, masked, foreach, serialization.

Same rules as `viz.common`: take plain data, return a matplotlib `Figure` (from
`new_figure`) or diagram text, never import marimo, never use pyplot state.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from matplotlib.figure import Figure

from torch_tour.viz.common import PALETTE, new_figure, to_numpy

__all__ = [
    "annotated_matrix",
    "complex_plane",
    "curve_panels",
    "distribution_grid",
    "histogram_grid",
    "loglog_chart",
    "overlaid_histograms",
    "point_clouds",
    "ragged_batch",
    "sparse_layouts",
]


def _is_discrete(values: np.ndarray) -> bool:
    """Integer-valued data with few distinct values reads better as bars than as bins."""
    return bool(np.all(values == np.round(values))) and np.unique(values).size <= 40


def histogram_grid(samples: Mapping[str, torch.Tensor], columns: int = 4, bins: int = 40) -> Figure:
    """One small histogram per named sample.

    Discrete samples get one bar per value. Continuous samples with extreme
    outliers (Cauchy) are cut at the 1st and 99th percentile, and the panel says
    so: a linear axis that included them would squeeze everything into one bin.
    """
    names = list(samples)
    rows = -(-len(names) // columns)
    fig = new_figure(2.7 * columns, 1.9 * rows)
    axes = fig.subplots(rows, columns, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for i, (ax, name) in enumerate(zip(axes.flat, names, strict=False)):
        ax.axis("on")
        values = to_numpy(samples[name]).ravel()
        color = PALETTE[i % len(PALETTE)]
        if _is_discrete(values):
            levels, counts = np.unique(values, return_counts=True)
            ax.bar(levels, counts / values.size, width=0.8, color=color)
            if levels.size <= 12:
                ax.set_xticks(levels)
        else:
            low, high = np.percentile(values, [1, 99])
            core_low, core_high = np.percentile(values, [25, 75])
            clipped = (values.max() - values.min()) > 20 * max(core_high - core_low, 1e-12)
            span = (low, high) if clipped else (values.min(), values.max())
            ax.hist(values, bins=bins, range=span, density=True, color=color)
            if clipped:
                ax.text(
                    0.97,
                    0.93,
                    "tails cut at 1% / 99%",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=6.5,
                )
        ax.set_title(name, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
    return fig


def point_clouds(
    clouds: Mapping[str, torch.Tensor], grid: int = 8, subtitles: Mapping[str, str] | None = None
) -> Figure:
    """Point sets in the unit square side by side, over a `grid` x `grid` lattice.

    Cells that contain no point are shaded, which makes the holes of a random
    sample visible at a glance.
    """
    subtitles = subtitles or {}
    fig = new_figure(3.3 * len(clouds), 3.6)
    axes = fig.subplots(1, len(clouds), squeeze=False)[0]
    for ax, (name, points) in zip(axes, clouds.items(), strict=True):
        p = to_numpy(points)
        counts, _, _ = np.histogram2d(p[:, 0], p[:, 1], bins=grid, range=[[0, 1], [0, 1]])
        for ix, iy in zip(*np.nonzero(counts == 0), strict=True):
            ax.fill_between(
                [ix / grid, (ix + 1) / grid],
                iy / grid,
                (iy + 1) / grid,
                color=PALETTE[3],
                alpha=0.25,
                linewidth=0,
            )
        ax.scatter(p[:, 0], p[:, 1], s=7, color=PALETTE[0], linewidths=0)
        ticks = [i / grid for i in range(grid + 1)]
        ax.set_xticks(ticks, labels=[])
        ax.set_yticks(ticks, labels=[])
        ax.grid(alpha=0.3, linewidth=0.5)
        ax.tick_params(length=0)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        title = name + (f"\n{subtitles[name]}" if name in subtitles else "")
        ax.set_title(title, fontsize=9)
    return fig


def loglog_chart(
    series: Mapping[str, Sequence[float]],
    x: Sequence[float],
    xlabel: str = "",
    ylabel: str = "",
    title: str = "",
    reference_slopes: Mapping[str, float] | None = None,
    logx: bool = True,
    xbase: float = 2,
) -> Figure:
    """Curves on logarithmic axes, with optional dashed guide lines of a given slope.

    On log-log axes a power law n**-k is a straight line of slope -k, so guides
    for n**-0.5 and n**-1 let the eye read off a convergence rate.
    """
    fig = new_figure()
    ax = fig.subplots()
    xs = np.asarray(list(x), dtype=float)
    for i, (name, values) in enumerate(series.items()):
        ax.plot(
            xs[: len(values)],
            list(values),
            marker="o",
            markersize=3,
            label=name,
            color=PALETTE[i % len(PALETTE)],
            linewidth=1.8,
        )
    first = next(iter(series.values()))
    for style, (label, slope) in zip(
        ("--", ":", "-."), (reference_slopes or {}).items(), strict=False
    ):
        ax.plot(
            xs,
            float(first[0]) * (xs / xs[0]) ** slope,
            linestyle=style,
            color="#999999",
            linewidth=1,
            label=label,
        )
    if logx:
        ax.set_xscale("log", base=xbase)
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25, which="both")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def _hist_as_density(ax, values: np.ndarray, low: float, high: float, bins: int = 40, **style):
    """Histogram of `values` inside [low, high], scaled by the full sample size.

    Normalizing by the samples inside the window instead would inflate the bars
    of a heavy-tailed sample and make them disagree with the true density.
    """
    inside = values[(values >= low) & (values <= high)]
    width = (high - low) / bins
    weights = np.full(inside.shape, 1.0 / (values.size * width))
    ax.hist(inside, bins=bins, range=(low, high), weights=weights, **style)


def distribution_grid(gallery: Mapping[str, Mapping[str, Any]], columns: int = 4) -> Figure:
    """One panel per distribution record, drawn according to its `kind`.

    density: curve of exp(log_prob) over a histogram of samples.
    mass:    bars of exp(log_prob) with sample frequencies as dots.
    scatter: two coordinates of multivariate samples.
    bars:    expected value per coordinate (bars) and sample mean (dots).
    """
    names = list(gallery)
    rows = -(-len(names) // columns)
    fig = new_figure(2.7 * columns, 2.0 * rows)
    axes = fig.subplots(rows, columns, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, name in zip(axes.flat, names, strict=False):
        ax.axis("on")
        record = gallery[name]
        kind = record["kind"]
        if kind == "density":
            x, density = to_numpy(record["x"]), to_numpy(record["density"])
            _hist_as_density(
                ax, to_numpy(record["samples"]), x[0], x[-1], color=PALETTE[5], alpha=0.6
            )
            ax.plot(x, density, color=PALETTE[0], linewidth=1.6)
            # Densities that diverge at the edge of their support would flatten the rest.
            ax.set_ylim(0, min(np.nanmax(density), 4 * np.nanpercentile(density, 90)) * 1.1)
            ax.set_yticks([])
        elif kind == "mass":
            k = to_numpy(record["x"])
            ax.bar(k, to_numpy(record["mass"]), width=0.8, color=PALETTE[5], alpha=0.8)
            ax.plot(k, to_numpy(record["frequency"]), "o", color=PALETTE[3], markersize=3)
            if k.size <= 12:
                ax.set_xticks(k)
            ax.set_yticks([])
        elif kind == "scatter":
            points = to_numpy(record["points"])
            ax.scatter(points[:, 0], points[:, 1], s=3, color=PALETTE[0], alpha=0.5, linewidths=0)
            ax.set_xlabel(record["labels"][0], fontsize=7, labelpad=1)
            ax.set_ylabel(record["labels"][1], fontsize=7, labelpad=1)
        elif kind == "bars":
            expected = to_numpy(record["expected"]).ravel()
            index = np.arange(expected.size)
            ax.bar(index, expected, width=0.8, color=PALETTE[5], alpha=0.8)
            ax.plot(index, to_numpy(record["observed"]).ravel(), "o", color=PALETTE[3], ms=4)
            ax.set_xticks(index)
        ax.set_title(name, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    return fig


def curve_panels(
    panels: Mapping[str, Mapping[str, tuple[Any, Any]]],
    columns: int = 3,
    histograms: Mapping[str, torch.Tensor] | None = None,
    hlines: Mapping[str, Mapping[str, float]] | None = None,
    xlabels: Mapping[str, str] | None = None,
    ylims: Mapping[str, tuple[float, float]] | None = None,
    panel_width: float = 3.4,
    panel_height: float = 2.6,
    legend: str = "all",
    logy: bool = False,
) -> Figure:
    """Several small line charts: `panels[title][label] = (x, y)`.

    `histograms[title]` draws samples behind the curves on the density scale,
    `hlines[title][label]` adds dashed horizontal reference values. With
    `legend="first"` only the first panel carries a legend, for grids in which
    every panel uses the same labels.
    """
    histograms, hlines, xlabels, ylims = histograms or {}, hlines or {}, xlabels or {}, ylims or {}
    titles = list(panels)
    columns = min(columns, len(titles))
    rows = -(-len(titles) // columns)
    fig = new_figure(panel_width * columns, panel_height * rows)
    axes = fig.subplots(rows, columns, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    styles = ["-", "--", ":", "-."]
    for number, (ax, title) in enumerate(zip(axes.flat, titles, strict=False)):
        ax.axis("on")
        curves = panels[title]
        if title in histograms:
            first_x = np.asarray(_plain_array(next(iter(curves.values()))[0]))
            _hist_as_density(
                ax,
                to_numpy(histograms[title]).ravel(),
                float(first_x.min()),
                float(first_x.max()),
                bins=50,
                color="#bbbbbb",
                alpha=0.6,
                label="samples",
            )
        for i, (label, (x, y)) in enumerate(curves.items()):
            ax.plot(
                _plain_array(x),
                _plain_array(y),
                label=label,
                color=PALETTE[i % len(PALETTE)],
                linestyle=styles[i % len(styles)],
                linewidth=1.7,
            )
        for j, (label, value) in enumerate(hlines.get(title, {}).items()):
            ax.axhline(value, color=PALETTE[(j + 3) % len(PALETTE)], linestyle=":", label=label)
        if logy:
            ax.set_yscale("log")
        if title in ylims:
            ax.set_ylim(*ylims[title])
        if title in xlabels:
            ax.set_xlabel(xlabels[title], fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        labeled = len(curves) + len(hlines.get(title, {})) + (title in histograms) > 1
        if labeled and (legend == "all" or number == 0):
            ax.legend(frameon=False, fontsize=7)
    return fig


def _plain_array(values: Any) -> np.ndarray:
    return to_numpy(values) if isinstance(values, torch.Tensor) else np.asarray(values, dtype=float)


def overlaid_histograms(
    samples: Mapping[str, torch.Tensor],
    vline: float | None = None,
    vline_label: str = "",
    xlabel: str = "",
    bins: int = 40,
) -> Figure:
    """Histograms of a few samples on one shared axis, to compare their spread."""
    fig = new_figure(6.0, 3.2)
    ax = fig.subplots()
    arrays = {name: to_numpy(values).ravel() for name, values in samples.items()}
    low = min(a.min() for a in arrays.values())
    high = max(a.max() for a in arrays.values())
    for i, (name, values) in enumerate(arrays.items()):
        ax.hist(values, bins=bins, range=(low, high), alpha=0.6, color=PALETTE[i], label=name)
    if vline is not None:
        ax.axvline(vline, color="black", linestyle="--", linewidth=1, label=vline_label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    return fig


def annotated_matrix(
    matrix: Sequence[Sequence[float | None]],
    row_names: Sequence[str],
    col_names: Sequence[str],
    title: str = "",
    missing: str = "n/a",
    fmt: str = "{:.2f}",
    cmap: str = "viridis",
) -> Figure:
    """A numeric table as a heatmap that also copes with infinite and missing cells.

    Finite values set the color scale; infinite cells are drawn dark with "∞",
    missing cells (None) are left grey with the `missing` text.
    """
    data = np.array(
        [[np.nan if v is None else float(v) for v in row] for row in matrix], dtype=float
    )
    finite = np.where(np.isfinite(data), data, np.nan)
    n_rows, n_cols = data.shape
    fig = new_figure(1.8 + 0.78 * n_cols, 1.2 + 0.42 * n_rows)
    ax = fig.subplots()
    ax.set_facecolor("#dddddd")
    image = ax.imshow(finite, cmap=cmap, aspect="auto")
    top = np.nanmax(finite) if np.isfinite(finite).any() else 1.0
    bottom = np.nanmin(finite) if np.isfinite(finite).any() else 0.0
    for r in range(n_rows):
        for c in range(n_cols):
            value = data[r, c]
            if np.isnan(value):
                text, color = missing, "#555555"
            elif np.isinf(value):
                ax.add_patch(_cell(c, r, "#222222"))
                text, color = "∞", "white"
            else:
                dark = (value - bottom) / max(top - bottom, 1e-12) < 0.6
                text, color = fmt.format(value), "white" if dark else "black"
            ax.text(c, r, text, ha="center", va="center", fontsize=7, color=color)
    ax.set_xticks(range(n_cols), col_names, rotation=40, ha="left", fontsize=8)
    ax.xaxis.tick_top()
    ax.set_yticks(range(n_rows), row_names, fontsize=8)
    ax.tick_params(length=0)
    fig.colorbar(image, ax=ax, shrink=0.8)
    if title:
        ax.set_xlabel(title, fontsize=9)
    return fig


def _cell(x: float, y: float, color: str):
    from matplotlib.patches import Rectangle

    return Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=color, edgecolor="none")


def complex_plane(
    points: Mapping[str, torch.Tensor] | None = None,
    paths: Mapping[str, torch.Tensor] | None = None,
    marks: Mapping[str, complex] | None = None,
    unit_circle: bool = True,
    title: str = "",
) -> Figure:
    """Complex numbers as points in the plane (real part right, imaginary part up).

    `points` are drawn as connected dots so that a shape keeps its identity
    under rotation and mirroring, `paths` as trajectories with an arrow-free
    line and a dot at the end, `marks` as crosses for single reference values.
    """
    fig = new_figure(4.6, 4.4)
    ax = fig.subplots()
    ax.axhline(0, color="#999999", linewidth=0.8)
    ax.axvline(0, color="#999999", linewidth=0.8)
    if unit_circle:
        angles = np.linspace(0, 2 * np.pi, 200)
        ax.plot(np.cos(angles), np.sin(angles), color="#999999", linestyle=":", linewidth=1)
    color = 0
    for name, values in (points or {}).items():
        z = to_numpy(values).ravel()
        ax.plot(z.real, z.imag, "o-", color=PALETTE[color], markersize=4, linewidth=1, label=name)
        color += 1
    for name, values in (paths or {}).items():
        z = to_numpy(values).ravel()
        ax.plot(z.real, z.imag, "-", color=PALETTE[color], linewidth=1.4, label=name)
        ax.plot(z.real[:1], z.imag[:1], "s", color=PALETTE[color], markersize=5)
        ax.plot(z.real[-1:], z.imag[-1:], "o", color=PALETTE[color], markersize=6)
        color += 1
    for name, value in (marks or {}).items():
        ax.plot([value.real], [value.imag], "x", color="black", markersize=9, label=name)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("real part")
    ax.set_ylabel("imaginary part")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def _array_rows(ax, array: torch.Tensor, x0: float, top: float, color: str) -> float:
    """Draw a 1-D or 2-D array as a grid of numbered cells; return its width."""
    from matplotlib.patches import Rectangle

    grid = array.reshape(1, -1) if array.ndim == 1 else array
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            value = grid[r, c].item()
            faint = array.is_floating_point() and value == 0
            ax.add_patch(
                Rectangle(
                    (x0 + c, top - r - 1),
                    1,
                    1,
                    facecolor="white" if faint else color,
                    edgecolor="#666666",
                    linewidth=0.6,
                )
            )
            text = f"{value:g}"
            ax.text(
                x0 + c + 0.5,
                top - r - 0.5,
                text,
                ha="center",
                va="center",
                fontsize=7.5,
                color="#aaaaaa" if faint else "black",
            )
    return float(grid.shape[1])


def sparse_layouts(result: Mapping[str, Any]) -> Figure:
    """The dense matrix next to the arrays each sparse layout stores for it.

    Index arrays are grey, stored values are colored; block layouts show their
    values as small dense tiles, including the zeros inside a stored block.
    """
    dense, layouts, block = result["dense"], result["layouts"], int(result["block"])
    index_color, value_color = "#dddddd", "#9fd3f2"
    rows, cols = dense.shape

    def height(parts: Mapping[str, torch.Tensor]) -> float:
        total = 0.0
        for array in parts.values():
            total += (array.shape[-2] if array.ndim >= 2 else 1) + 0.6
        return total

    heights = [height(parts) + 0.8 for parts in layouts.values()]
    fig = new_figure(9.6, 0.27 * sum(heights) + 0.4)
    grid = fig.add_gridspec(len(layouts), 2, width_ratios=[1.2, 2.4], height_ratios=heights)

    ax = fig.add_subplot(grid[:, 0])
    _array_rows(ax, dense, 0, rows, value_color)
    for r in range(0, rows + 1, block):
        ax.plot([0, cols], [r, r], color="black", linewidth=1.4)
    for c in range(0, cols + 1, block):
        ax.plot([c, c], [0, rows], color="black", linewidth=1.4)
    for r in range(rows):
        ax.text(-0.3, rows - r - 0.5, str(r), ha="right", va="center", fontsize=7, color="#666666")
    for c in range(cols):
        ax.text(c + 0.5, rows + 0.2, str(c), ha="center", va="bottom", fontsize=7, color="#666666")
    ax.set_xlim(-1, cols + 0.2)
    ax.set_ylim(-0.5, rows + 1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"dense matrix ({block}x{block} blocks outlined)", fontsize=9)

    for i, (name, parts) in enumerate(layouts.items()):
        ax = fig.add_subplot(grid[i, 1])
        top, widest = heights[i] - 0.8, 0.0
        for label, array in parts.items():
            is_values = label.startswith("values")
            rows_here = array.shape[-2] if array.ndim >= 2 else 1
            ax.text(-0.4, top - rows_here / 2, label, ha="right", va="center", fontsize=8)
            if array.ndim == 3:
                x = 0.0
                for tile in array:
                    x += _array_rows(ax, tile, x, top, value_color) + 0.5
                widest = max(widest, x)
            else:
                color = value_color if is_values else index_color
                widest = max(widest, _array_rows(ax, array, 0, top, color))
            top -= rows_here + 0.6
        ax.set_xlim(-6.0, max(widest, 12) + 0.5)
        ax.set_ylim(top, heights[i] - 0.3)
        ax.set_aspect("equal", adjustable="box", anchor="W")
        ax.axis("off")
        ax.set_title(name, fontsize=9, loc="left")
    return fig


def ragged_batch(lengths: Sequence[int] | torch.Tensor, title: str = "") -> Figure:
    """A ragged batch stored two ways, drawn at the same scale.

    Top: the padded batch, one row per sequence, padding in grey. Bottom: the
    packed `values` of a jagged nested tensor, wrapped at the same width, so
    the two areas compare directly. Colors alternate per sequence, which makes
    the offsets visible as color changes.
    """
    lengths = [int(n) for n in (lengths.tolist() if isinstance(lengths, torch.Tensor) else lengths)]
    width, tokens = max(lengths), sum(lengths)
    grey = np.array([0.88, 0.88, 0.88, 1.0])
    colors = [np.array([*_rgb(PALETTE[i % 2]), 1.0]) for i in range(2)]

    padded = np.tile(grey, (len(lengths), width, 1))
    for row, n in enumerate(lengths):
        padded[row, :n] = colors[row % 2]
    packed_rows = -(-tokens // width)
    packed = np.ones((packed_rows, width, 4))
    flat = np.concatenate([np.tile(colors[i % 2], (n, 1)) for i, n in enumerate(lengths)])
    packed.reshape(-1, 4)[:tokens] = flat

    # Square cells, as large as fits: small batches stay readable cell by cell.
    cell = min(0.32, 6.4 / width)
    # At least wide enough for the panel titles.
    fig = new_figure(max(cell * width + 0.6, 4.6), cell * (len(lengths) + packed_rows) + 0.9)
    axes = fig.subplots(2, 1, height_ratios=[len(lengths), max(packed_rows, 1)])
    shown = [
        (padded, f"padded: {len(lengths)} x {width} = {len(lengths) * width} slots"),
        (packed, f"nested values(): {tokens} rows, no padding"),
    ]
    for ax, (image, label) in zip(axes, shown, strict=True):
        ax.imshow(image, aspect="equal", interpolation="nearest")
        if width <= 40:
            # Cell borders, so that single tokens can be counted.
            rows_here = image.shape[0]
            ax.vlines(np.arange(width + 1) - 0.5, -0.5, rows_here - 0.5, color="white", lw=1)
            ax.hlines(np.arange(rows_here + 1) - 0.5, -0.5, width - 0.5, color="white", lw=1)
        ax.set_title(label, fontsize=9, loc="left")
        ax.set_anchor("W")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("sequence", fontsize=8)
    if title:
        fig.suptitle(title, fontsize=10)
    return fig


def _rgb(color: str) -> tuple[float, float, float]:
    color = color.lstrip("#")
    return tuple(int(color[i : i + 2], 16) / 255 for i in (0, 2, 4))  # type: ignore[return-value]
