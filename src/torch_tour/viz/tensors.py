"""Figures for core/02 to core/06: memory layout, indexing, math, linear algebra, spectral.

Same rules as `viz.common`: take plain data, return a matplotlib `Figure` (from
`new_figure`) or diagram text, never import marimo, never use pyplot state.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from matplotlib import colormaps
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from torch_tour.viz.common import PALETTE, new_figure, to_numpy

__all__ = [
    "broadcast_figure",
    "cell_panels",
    "curve_grid",
    "factor_heatmaps",
    "image_panels",
    "labeled_strips",
    "line_panels",
    "low_rank_figure",
    "pieces_figure",
    "reduction_figure",
    "signed_heatmaps",
    "spectrogram_figure",
    "stride_map",
    "xy_curves",
]

_GREY = "#E6E6E6"
_INK = "#333333"
# Neutral fill for index and mask cells: they say where to look, they are not data.
_INDEX_TINT = "#F3D9A4"


def _ink_for(color: Any) -> str:
    """Black or white, whichever reads better on `color`."""
    r, g, b, _ = to_rgba(color)
    # Perceived luminance (Rec. 709 weights); the threshold is the usual midpoint.
    return "black" if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.5 else "white"


def _fmt(value: float) -> str:
    """A number short enough to fit in a cell."""
    if value != value:
        return "nan"
    if value in (float("inf"), float("-inf")):
        return "inf" if value > 0 else "-inf"
    if float(value).is_integer() and abs(value) < 1e5:
        return f"{value:.0f}"
    if abs(value) >= 1000 or 0 < abs(value) < 0.01:
        return f"{value:.1e}"
    return f"{value:.2f}"


def _draw_cells(
    ax,
    values,
    colors: Sequence[Sequence[Any]],
    fontsize: float = 8,
    texts: Sequence[Sequence[str]] | None = None,
    frame: tuple[int, int] | None = None,
    origin: tuple[float, float] = (0.0, 0.0),
) -> None:
    """A grid of colored cells with a number in each. Row 0 is at the top.

    `frame` is the (columns, rows) the axes should span. Panels drawn with the
    same frame get cells of the same size, whatever their own grid is.
    """
    rows, cols = len(colors), len(colors[0]) if colors else 0
    x0, y0 = origin
    for r in range(rows):
        for c in range(cols):
            color = colors[r][c]
            ax.add_patch(
                Rectangle((x0 + c, y0 + r), 1, 1, facecolor=color, edgecolor="white", linewidth=1.5)
            )
            text = texts[r][c] if texts is not None else _fmt(float(values[r][c]))
            ax.text(
                x0 + c + 0.5,
                y0 + r + 0.5,
                text,
                ha="center",
                va="center",
                fontsize=fontsize,
                color=_ink_for(color),
            )
    span_x, span_y = frame if frame is not None else (max(cols, 1), max(rows, 1))
    ax.set_xlim(0, span_x)
    ax.set_ylim(span_y, 0)
    ax.set_aspect("equal")
    ax.set_anchor("NW")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _as_grid(t: torch.Tensor) -> torch.Tensor:
    """Any tensor as a 2-D grid: scalars and vectors become one row, higher ranks stack rows."""
    t = t.detach().cpu()
    if t.ndim == 0:
        return t.reshape(1, 1)
    if t.ndim == 1:
        return t.reshape(1, -1)
    return t.reshape(-1, t.shape[-1])


def stride_map(result: Mapping[str, Any]) -> Figure:
    """The flat storage on top, a view of it below, same color for the same slot.

    Takes the dict returned by `t02_memory_layout.stride_map`. Slots the view
    does not reach are grey, so a slice or a diagonal shows what it skips.
    """
    storage = result["storage"]
    positions = _as_grid(result["positions"])
    n = storage.numel()
    cmap = colormaps["viridis"]
    slot_color = [cmap(i / max(n - 1, 1)) for i in range(n)]
    used = set(positions.reshape(-1).tolist())

    rows, cols = positions.shape
    # One axes for both grids, so storage cells and view cells have the same size.
    span_x, span_y = max(n, cols), rows + 2.4
    cell = min(0.5, 10.5 / span_x)
    fig = new_figure(span_x * cell + 0.3, span_y * cell + 0.3)
    ax = fig.subplots()
    _draw_cells(
        ax,
        [storage.tolist()],
        [[slot_color[i] if i in used else _GREY for i in range(n)]],
        texts=[[str(i) for i in range(n)]],
        origin=(0, 0.6),
    )
    _draw_cells(
        ax,
        positions.tolist(),
        [[slot_color[p] for p in row] for row in positions.tolist()],
        origin=(0, 2.4),
        frame=(span_x, span_y),
    )
    ax.text(0, 0.45, "storage: one flat buffer (number = slot)", fontsize=9, va="bottom")
    ax.text(
        0,
        2.25,
        f"{result['view']}: shape {result['shape']}, stride {result['stride']}, "
        f"offset {result['storage_offset']}",
        fontsize=9,
        va="bottom",
    )
    return fig


def labeled_strips(strips: Mapping[str, torch.Tensor], legend: str = "") -> Figure:
    """Rows of cells colored by a small integer label, e.g. the channel of each storage slot."""
    names = list(strips)
    length = max(int(s.numel()) for s in strips.values())
    fig = new_figure(min(0.36 * length + 0.8, 11.0), 0.95 * len(names) + 0.3)
    axes = fig.subplots(len(names), 1, squeeze=False)
    for ax, name in zip(axes[:, 0], names, strict=True):
        labels = [int(v) for v in strips[name].reshape(-1).tolist()]
        # Fixed palette order: label 0 is always blue, 1 always orange, and so on.
        colors = [[PALETTE[v % len(PALETTE)] for v in labels]]
        _draw_cells(ax, [labels], colors, fontsize=7)
        ax.set_title(name + (f"  ({legend})" if legend else ""), fontsize=9, loc="left")
    return fig


def cell_panels(
    panels: Mapping[str, torch.Tensor],
    highlight: Mapping[str, torch.Tensor] | None = None,
    value_range: tuple[float, float] | None = None,
    columns: int = 4,
    cmap: str = "viridis",
    plain: Sequence[str] = (),
) -> Figure:
    """Small tensors as grids of numbered cells, one titled panel each.

    All panels share one color scale, so a value has the same color wherever it
    appears: that is what lets the eye follow a cell from a source to a result.
    `highlight[name]` is a boolean tensor; cells where it is False are drawn
    grey (not read, or not written). Panels named in `plain` hold indices or
    masks rather than data: they are drawn in a neutral tint, off the scale.
    """
    highlight = highlight or {}
    grids = {name: _as_grid(t) for name, t in panels.items()}
    numeric = [g.to(torch.float64) for name, g in grids.items() if g.numel() and name not in plain]
    finite = [g[torch.isfinite(g)] for g in numeric]
    finite = [g for g in finite if g.numel()]
    if value_range is None:
        low = min((float(g.min()) for g in finite), default=0.0)
        high = max((float(g.max()) for g in finite), default=1.0)
    else:
        low, high = value_range
    span = (high - low) or 1.0
    colormap = colormaps[cmap]

    names = list(grids)
    columns = min(columns, len(names))
    n_rows = -(-len(names) // columns)
    # Column widths and row heights follow the largest grid in them, and every
    # panel spans its whole slot: that keeps all cells the same size.
    # A column is also at least as wide as its longest title (about 6 characters per cell).
    col_w = [
        max(max(grids[n].shape[1], 1, -(-len(n) // 6)) for n in names[c::columns])
        for c in range(columns)
    ]
    row_h = [
        max(max(grids[n].shape[0], 1) for n in names[r * columns : (r + 1) * columns])
        for r in range(n_rows)
    ]
    cell = min(0.46, 10.5 / (sum(col_w) + 0.8 * columns))
    fig = new_figure(
        (sum(col_w) + 0.8 * columns) * cell + 0.2, (sum(row_h) + 1.0 * n_rows) * cell + 0.2
    )
    axes = fig.subplots(n_rows, columns, squeeze=False, width_ratios=col_w, height_ratios=row_h)
    for ax in axes.flat:
        ax.axis("off")
    for i, name in enumerate(names):
        ax = axes.flat[i]
        frame = (col_w[i % columns], row_h[i // columns])
        grid = grids[name]
        ax.axis("on")
        ax.set_title(name, fontsize=8.5, loc="left")
        if grid.numel() == 0:
            _draw_cells(ax, [], [], frame=frame)
            ax.text(0.1, 0.5, "empty", va="center", fontsize=8, color=_INK)
            continue
        mask = _as_grid(highlight[name]).bool() if name in highlight else None
        values = grid.to(torch.float64)
        colors, texts = [], []
        for r in range(grid.shape[0]):
            row_colors, row_texts = [], []
            for c in range(grid.shape[1]):
                value = float(values[r, c])
                if grid.dtype == torch.bool:
                    row_texts.append("T" if value else "F")
                else:
                    row_texts.append(_fmt(value))
                lit = mask is None or bool(mask[r, c])
                if name in plain:
                    is_false = grid.dtype == torch.bool and not value
                    row_colors.append(_GREY if is_false else _INDEX_TINT)
                elif not lit or value != value:
                    row_colors.append(_GREY)
                else:
                    clipped = min(max((value - low) / span, 0.0), 1.0)
                    row_colors.append(colormap(clipped))
            colors.append(row_colors)
            texts.append(row_texts)
        _draw_cells(ax, values.tolist(), colors, fontsize=7.5, texts=texts, frame=frame)
    return fig


def pieces_figure(pieces: Sequence[torch.Tensor], title: str = "") -> Figure:
    """The pieces of a split (or the inputs of a join), one color per piece.

    Each piece is drawn as its own grid with its values written in, so both the
    shapes and where the values went are visible.
    """
    grids = [_as_grid(p) for p in pieces]
    widths = [max(g.shape[1], 1) for g in grids]
    tallest = max(max(g.shape[0], 1) for g in grids)
    total = sum(widths) + 0.8 * len(grids)
    cell = min(0.46, 10.5 / total)
    fig = new_figure(total * cell + 0.2, (tallest + 1.0) * cell + (0.5 if title else 0.2))
    axes = fig.subplots(1, len(grids), squeeze=False, width_ratios=widths)
    for i, (ax, grid) in enumerate(zip(axes[0], grids, strict=True)):
        color = PALETTE[i % len(PALETTE)]
        # A light tint keeps the numbers readable in every palette color.
        tint = tuple(0.45 * c + 0.55 for c in to_rgba(color)[:3])
        frame = (widths[i], tallest)
        if grid.numel():
            colors = [[tint] * grid.shape[1] for _ in range(grid.shape[0])]
            _draw_cells(ax, grid.tolist(), colors, 7.5, frame=frame)
        else:
            _draw_cells(ax, [], [], frame=frame)
        shape = "×".join(str(s) for s in pieces[i].shape) or "scalar"
        ax.set_title(f"[{i}]  {shape}", fontsize=8.5, loc="left")
    if title:
        fig.suptitle(title, fontsize=10)
    return fig


def broadcast_figure(a: torch.Tensor, b: torch.Tensor, result: torch.Tensor) -> Figure:
    """Two operands, each as stored and as stretched by broadcasting, and the result.

    Stretched copies are drawn paler than the stored values: they exist only as
    a stride of 0, not as memory.
    """
    shape = tuple(result.shape)
    stretched = {"a": a.broadcast_to(shape), "b": b.broadcast_to(shape)}
    stored = {"a": a, "b": b}
    values = torch.cat(
        [result.reshape(-1).double(), a.reshape(-1).double(), b.reshape(-1).double()]
    )
    low, high = float(values.min()), float(values.max())
    span = (high - low) or 1.0
    cmap = colormaps["viridis"]

    grid = _as_grid(result)
    rows, cols = grid.shape
    cell = 0.46
    fig = new_figure(min(3 * (cols * cell + 0.6), 11.0), rows * cell + 0.9)
    axes = fig.subplots(1, 3)
    for ax, name in zip(axes[:2], ("a", "b"), strict=True):
        full = _as_grid(stretched[name]).double()
        # A cell is "stored" when it is the first along every stretched dimension.
        own = torch.ones(shape, dtype=torch.bool)
        padded = (1,) * (len(shape) - stored[name].ndim) + tuple(stored[name].shape)
        for dim, (have, want) in enumerate(zip(padded, shape, strict=True)):
            if have != want:
                index = [slice(None)] * len(shape)
                index[dim] = slice(1, None)
                own[tuple(index)] = False
        own = _as_grid(own)
        colors = []
        for r in range(rows):
            row = []
            for c in range(cols):
                rgba = cmap((float(full[r, c]) - low) / span)
                if not bool(own[r, c]):
                    # Blend towards white: same hue, visibly "not real memory".
                    rgba = tuple(0.35 * v + 0.65 for v in rgba[:3])
                row.append(rgba)
            colors.append(row)
        _draw_cells(ax, full.tolist(), colors, fontsize=7.5)
        ax.set_title(f"{name}: {tuple(stored[name].shape)} → {shape}", fontsize=9)
    full = grid.double()
    _draw_cells(
        axes[2],
        full.tolist(),
        [[cmap((float(full[r, c]) - low) / span) for c in range(cols)] for r in range(rows)],
        fontsize=7.5,
    )
    axes[2].set_title(f"a + b: {shape}", fontsize=9)
    return fig


def reduction_figure(
    matrix: torch.Tensor, over_rows: torch.Tensor, over_cols: torch.Tensor, name: str = "sum"
) -> Figure:
    """A matrix with its reduction over dim 0 below it and over dim 1 to its right.

    The layout is the point: `dim=0` collapses the rows (the result has one
    value per column), `dim=1` collapses the columns.
    """
    m = matrix.detach().cpu().double()
    rows, cols = m.shape
    cmap = colormaps["viridis"]

    def colored(values: torch.Tensor) -> list[list[Any]]:
        v = values.double()
        finite = v[torch.isfinite(v)]
        low = float(finite.min()) if finite.numel() else 0.0
        high = float(finite.max()) if finite.numel() else 1.0
        span = (high - low) or 1.0
        return [[_GREY if x != x else cmap((x - low) / span) for x in row] for row in v.tolist()]

    # One axes for the three grids: the reduced row and column then line up
    # with the columns and rows they summarise.
    gap = 0.5
    span_x, span_y = cols + gap + 1, rows + gap + 1
    cell = min(0.5, 10.5 / span_x)
    fig = new_figure(span_x * cell + 1.6, span_y * cell + 0.75)
    ax = fig.subplots()
    right = over_cols.detach().cpu().double().reshape(rows, 1)
    below = over_rows.detach().cpu().double().reshape(1, cols)
    _draw_cells(ax, m.tolist(), colored(m))
    _draw_cells(ax, right.tolist(), colored(right), origin=(cols + gap, 0))
    _draw_cells(ax, below.tolist(), colored(below), origin=(0, rows + gap), frame=(span_x, span_y))
    ax.set_title(f"x  {tuple(m.shape)}", fontsize=9, loc="left")
    ax.text(span_x + 0.15, rows / 2, f"{name}(dim=1)", fontsize=9, va="center")
    ax.text(cols / 2, span_y + 0.15, f"{name}(dim=0)", fontsize=9, ha="center", va="top")
    return fig


def _robust_limits(values: torch.Tensor) -> tuple[float, float] | None:
    """y limits that follow the bulk of a curve and cut off its poles.

    tan or digamma shoot off to huge values near a pole; scaling the axis to
    those few points would flatten everything else into a line.
    """
    y = values.detach().to(torch.float64).flatten()
    y = y[torch.isfinite(y)]
    if y.numel() < 2:
        return None
    q_low, q_high = torch.quantile(y, torch.tensor([0.02, 0.98], dtype=torch.float64)).tolist()
    span = (q_high - q_low) or 1.0
    low = max(float(y.min()), q_low - 0.5 * span)
    high = min(float(y.max()), q_high + 0.5 * span)
    margin = 0.06 * ((high - low) or 1.0)
    return low - margin, high + margin


def curve_grid(
    x: torch.Tensor,
    curves: Mapping[str, torch.Tensor],
    columns: int = 4,
    ylim: tuple[float, float] | None = None,
    xlabel: str = "x",
) -> Figure:
    """One small panel per function over a shared x axis.

    Small multiples instead of one crowded plot: with a dozen curves in one
    axes nobody can tell which line is which.
    """
    names = list(curves)
    columns = min(columns, max(len(names), 1))
    rows = -(-len(names) // columns)
    fig = new_figure(min(2.5 * columns, 11.0), 1.75 * rows + 0.2)
    axes = fig.subplots(rows, columns, squeeze=False, sharex=True)
    xs = to_numpy(x)
    for ax in axes.flat:
        ax.axis("off")
    for ax, name in zip(axes.flat, names, strict=False):
        ax.axis("on")
        ys = to_numpy(curves[name].to(torch.float64))
        ax.axhline(0, color="#BBBBBB", linewidth=0.6)
        ax.plot(xs, ys, color=PALETTE[0], linewidth=1.6)
        if ylim is not None:
            ax.set_ylim(*ylim)
        else:
            limits = _robust_limits(curves[name])
            if limits is not None:
                ax.set_ylim(*limits)
        ax.set_title(name, fontsize=8.5)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(xlabel, fontsize=8)
    return fig


def line_panels(
    panels: Sequence[Mapping[str, Any]], columns: int = 2, height: float = 2.8
) -> Figure:
    """Several line charts side by side.

    Each panel is a dict: `x`, `series` (name -> y values), and optionally
    `title`, `xlabel`, `ylabel`, `logx`, `logy`, `ylim`, `xlim`, `markers`,
    `vlines` (x positions to mark) and `scatter` (name -> (x, y) drawn as dots). Series get the palette colors in order and
    a legend whenever a panel has more than one.
    """
    columns = min(columns, len(panels))
    rows = -(-len(panels) // columns)
    fig = new_figure(min(5.2 * columns, 11.0), height * rows)
    axes = fig.subplots(rows, columns, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, panel in zip(axes.flat, panels, strict=False):
        ax.axis("on")
        xs = panel.get("x")
        for i, (name, ys) in enumerate(panel["series"].items()):
            y = to_numpy(torch.as_tensor(ys).to(torch.float64))
            x = to_numpy(torch.as_tensor(xs).to(torch.float64)) if xs is not None else range(len(y))
            ax.plot(
                x,
                y,
                label=name,
                color=PALETTE[i % len(PALETTE)],
                linewidth=1.6,
                marker="o" if panel.get("markers") else None,
                markersize=3.5,
            )
        offset = len(panel["series"])
        for j, (name, (px, py)) in enumerate(panel.get("scatter", {}).items()):
            ax.scatter(
                to_numpy(torch.as_tensor(px).to(torch.float64)),
                to_numpy(torch.as_tensor(py).to(torch.float64)),
                label=name,
                color=PALETTE[(offset + j) % len(PALETTE)],
                s=14,
                zorder=3,
            )
        for position in panel.get("vlines", ()):
            ax.axvline(position, color="#888888", linewidth=0.9, linestyle="--")
        if panel.get("logx"):
            ax.set_xscale("log")
        if panel.get("logy"):
            ax.set_yscale("log")
        if panel.get("ylim"):
            ax.set_ylim(*panel["ylim"])
        if panel.get("xlim"):
            ax.set_xlim(*panel["xlim"])
        ax.set_xlabel(panel.get("xlabel", ""), fontsize=8.5)
        ax.set_ylabel(panel.get("ylabel", ""), fontsize=8.5)
        ax.set_title(panel.get("title", ""), fontsize=9.5)
        ax.tick_params(labelsize=7.5)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        entries = len(panel["series"]) + len(panel.get("scatter", {}))
        if entries > 1:
            ax.legend(frameon=False, fontsize=7.5, ncols=2 if entries > 5 else 1)
    return fig


def signed_heatmaps(
    panels: Mapping[str, torch.Tensor],
    columns: int = 4,
    extent: tuple[float, float, float, float] | None = None,
    xlabel: str = "",
    ylabel: str = "",
    annotate: bool = False,
    shared_scale: bool = False,
    robust: float = 0.0,
) -> Figure:
    """Matrices with positive and negative entries, on a diverging scale centred at zero.

    White is zero, blue negative, red positive, so sign and size can be read at
    a glance. Each panel has its own symmetric range unless `shared_scale`;
    `robust=0.9` clips that range at the 90th percentile of the magnitudes, for
    surfaces with poles (larger values saturate).
    Complex tensors are shown by magnitude. Cells without a value (nan) stay grey.
    """
    names = list(panels)
    columns = min(columns, max(len(names), 1))
    rows = -(-len(names) // columns)
    fig = new_figure(min(2.7 * columns, 11.0), 2.35 * rows)
    axes = fig.subplots(rows, columns, squeeze=False)
    grids = {}
    for name in names:
        t = panels[name].detach().cpu()
        grids[name] = to_numpy(_as_grid(t.abs() if t.is_complex() else t).to(torch.float64))
    everything = max(
        (float(abs(g[g == g]).max()) for g in grids.values() if (g == g).any()), default=1.0
    )
    for ax in axes.flat:
        ax.axis("off")
    for ax, name in zip(axes.flat, names, strict=False):
        ax.axis("on")
        data = grids[name]
        finite = data[(data == data) & (abs(data) != float("inf"))]
        if shared_scale:
            limit = everything
        elif finite.size and robust:
            # Near a pole (x / y around y = 0) a few cells dwarf the rest; a
            # percentile keeps the color range on the bulk of the surface.
            ordered = sorted(abs(finite).ravel().tolist())
            limit = ordered[int(robust * (len(ordered) - 1))]
        else:
            limit = float(abs(finite).max()) if finite.size else 1.0
        limit = limit or 1.0
        ax.set_facecolor(_GREY)
        image = ax.imshow(
            data,
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            aspect="auto" if extent else "equal",
            extent=extent,
            origin="lower" if extent else "upper",
            interpolation="nearest",
        )
        if annotate and data.size <= 64:
            for r in range(data.shape[0]):
                for c in range(data.shape[1]):
                    shade = abs(data[r, c]) / limit
                    ax.text(
                        c,
                        r,
                        _fmt(float(data[r, c])),
                        ha="center",
                        va="center",
                        fontsize=6.5,
                        color="white" if shade > 0.6 else "black",
                    )
        if extent:
            ax.tick_params(labelsize=7)
            ax.set_xlabel(xlabel, fontsize=8)
            ax.set_ylabel(ylabel, fontsize=8)
        else:
            ax.set_xticks([])
            ax.set_yticks([])
        if not annotate:
            bar = fig.colorbar(image, ax=ax, shrink=0.85, pad=0.03)
            bar.ax.tick_params(labelsize=6.5)
        ax.set_title(name, fontsize=8.5)
    return fig


def factor_heatmaps(
    factors: Mapping[str, torch.Tensor], title: str = "", annotate: bool | None = None
) -> Figure:
    """The factors of a decomposition in a row, sized by their shapes.

    One shared diverging scale would hide small factors next to large ones, so
    every factor is scaled on its own and carries its range in the title.
    """
    names = list(factors)
    grids = []
    for name in names:
        t = factors[name].detach().cpu()
        t = t.abs() if t.is_complex() else t
        grids.append(to_numpy(_as_grid(t).to(torch.float64)))
    widths = [max(g.shape[1], 1) for g in grids]
    tallest = max(g.shape[0] for g in grids)
    cell = 0.42 if tallest <= 8 else 3.2 / tallest
    fig = new_figure(
        min(sum(widths) * cell + 0.55 * len(names) + 0.5, 11.0), max(tallest * cell, 1.2) + 1.0
    )
    axes = fig.subplots(1, len(names), squeeze=False, width_ratios=widths)
    for ax, name, data in zip(axes[0], names, grids, strict=True):
        limit = float(abs(data).max()) or 1.0
        ax.imshow(data, cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest")
        show = annotate if annotate is not None else data.size <= 36
        if show:
            for r in range(data.shape[0]):
                for c in range(data.shape[1]):
                    ax.text(
                        c,
                        r,
                        f"{data[r, c]:.2f}".replace("-0.00", "0.00"),
                        ha="center",
                        va="center",
                        fontsize=6,
                        color="white" if abs(data[r, c]) / limit > 0.6 else "black",
                    )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_anchor("N")
        ax.set_title(f"{name}\n|max| {limit:.2g}", fontsize=8.5)
    if title:
        fig.suptitle(title, fontsize=10)
    return fig


def xy_curves(
    curves: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    dots: bool = False,
    size: float = 4.2,
) -> Figure:
    """Curves or point clouds in the plane, drawn with equal axis scales.

    Equal scales matter here: a circle must look like a circle for unit balls,
    rotations and eigenvalues in the complex plane to read correctly.
    """
    fig = new_figure(size + (1.4 if len(curves) > 1 else 0.0), size)
    ax = fig.subplots()
    ax.axhline(0, color="#BBBBBB", linewidth=0.6)
    ax.axvline(0, color="#BBBBBB", linewidth=0.6)
    for i, (name, (x, y)) in enumerate(curves.items()):
        xs = to_numpy(torch.as_tensor(x).to(torch.float64))
        ys = to_numpy(torch.as_tensor(y).to(torch.float64))
        color = PALETTE[i % len(PALETTE)]
        if dots:
            ax.scatter(xs, ys, s=10, color=color, label=name, alpha=0.8, linewidths=0)
        else:
            ax.plot(xs, ys, color=color, linewidth=1.6, label=name)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel(xlabel, fontsize=8.5)
    ax.set_ylabel(ylabel, fontsize=8.5)
    ax.tick_params(labelsize=7.5)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    if len(curves) > 1:
        ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    if title:
        ax.set_title(title, fontsize=9.5)
    return fig


def low_rank_figure(result: Mapping[str, Any]) -> Figure:
    """An image, its rank-k approximation, what was lost, and the singular values.

    Takes the dict returned by `t05_linalg.low_rank_image`. The two images share
    one grey scale so they can be compared; the difference has its own
    diverging scale because it is signed and much smaller.
    """
    image = to_numpy(result["image"])
    approximation = to_numpy(result["approximation"])
    difference = to_numpy(result["difference"])
    singular = result["singular values"].detach().to(torch.float64)
    rank = int(result["rank"])
    low, high = float(image.min()), float(image.max())

    fig = new_figure(10.5, 2.9)
    axes = fig.subplots(1, 4, width_ratios=[1, 1, 1.12, 1.5])
    axes[0].imshow(image, cmap="gray", vmin=low, vmax=high, interpolation="nearest")
    axes[0].set_title("original", fontsize=9.5)
    axes[1].imshow(approximation, cmap="gray", vmin=low, vmax=high, interpolation="nearest")
    axes[1].set_title(f"rank {rank}", fontsize=9.5)
    limit = float(abs(difference).max()) or 1.0
    shown = axes[2].imshow(
        difference, cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest"
    )
    axes[2].set_title(f"difference (error {result['relative error']:.1%})", fontsize=9.5)
    bar = fig.colorbar(shown, ax=axes[2], shrink=0.8, pad=0.03)
    bar.ax.tick_params(labelsize=6.5)
    for ax in axes[:3]:
        ax.set_xticks([])
        ax.set_yticks([])

    ax = axes[3]
    index = torch.arange(1, singular.numel() + 1)
    # Singular values at rounding level would stretch the log axis for nothing.
    floor = float(singular.max()) * 1e-8
    kept = to_numpy(singular.clamp(min=floor))
    ax.plot(to_numpy(index[:rank]), kept[:rank], color=PALETTE[0], linewidth=1.8, label="kept")
    ax.plot(
        to_numpy(index[rank - 1 :]),
        kept[rank - 1 :],
        color=PALETTE[7],
        linewidth=1.8,
        label="dropped",
    )
    ax.axvline(rank, color="#888888", linewidth=0.9, linestyle="--")
    ax.set_yscale("log")
    ax.set_xlabel("index", fontsize=8.5)
    ax.set_title("singular values", fontsize=9.5)
    ax.tick_params(labelsize=7.5)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    return fig


def image_panels(
    panels: Mapping[str, torch.Tensor],
    cmaps: Mapping[str, str] | None = None,
    share: Sequence[str] = (),
) -> Figure:
    """2-D tensors as images in a row.

    Panels named in `share` use one common value range, so brightness can be
    compared between them (an image and its filtered version); every other
    panel is scaled on its own. Default colormap: grey.
    """
    cmaps = cmaps or {}
    names = list(panels)
    data = {name: to_numpy(panels[name]) for name in names}
    shared = [data[name] for name in share if name in data]
    low = min((float(d.min()) for d in shared), default=0.0)
    high = max((float(d.max()) for d in shared), default=1.0)
    fig = new_figure(min(2.7 * len(names), 11.0), 2.95)
    axes = fig.subplots(1, len(names), squeeze=False)[0]
    for ax, name in zip(axes, names, strict=True):
        limits = {"vmin": low, "vmax": high} if name in share else {}
        ax.imshow(data[name], cmap=cmaps.get(name, "gray"), interpolation="nearest", **limits)
        ax.set_title(name, fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])
    return fig


def spectrogram_figure(result: Mapping[str, Any], dynamic_range: float = 80.0) -> Figure:
    """A waveform with its spectrogram underneath, on a shared time axis.

    Takes the dict returned by `t06_spectral_special.spectrogram`. Loudness is
    in decibels on one sequential scale; everything more than `dynamic_range`
    dB below the peak is drawn as the darkest color.
    """
    decibels = to_numpy(result["decibels"])
    times = to_numpy(result["frame times"])
    freqs = to_numpy(result["bin frequencies"])
    fig = new_figure(8.5, 4.6)
    top, bottom = fig.subplots(2, 1, height_ratios=[1, 3], sharex=True)
    top.plot(to_numpy(result["time"]), to_numpy(result["signal"]), color=PALETTE[0], linewidth=0.6)
    top.set_ylabel("signal", fontsize=8.5)
    top.tick_params(labelsize=7.5)
    top.spines[["top", "right"]].set_visible(False)

    peak = float(decibels.max())
    # Each frame covers one hop; centre the cells on the frame times.
    step = float(times[1] - times[0]) if len(times) > 1 else 1.0
    image = bottom.imshow(
        decibels,
        origin="lower",
        aspect="auto",
        cmap="magma",
        vmin=peak - dynamic_range,
        vmax=peak,
        extent=(times[0] - step / 2, times[-1] + step / 2, freqs[0], freqs[-1]),
        interpolation="nearest",
    )
    bottom.set_xlabel("time (s)", fontsize=8.5)
    bottom.set_ylabel("frequency (Hz)", fontsize=8.5)
    bottom.tick_params(labelsize=7.5)
    bar = fig.colorbar(image, ax=bottom, pad=0.02)
    bar.set_label("dB", fontsize=8)
    bar.ax.tick_params(labelsize=7)
    return fig
