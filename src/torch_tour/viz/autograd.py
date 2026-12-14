"""Figures for core/14 to core/18: autograd, custom functions, forward mode, torch.func, checkpointing.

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
    "curves",
    "flow_figure",
    "graph_mermaid",
    "grouped_bars",
    "matrix_pair",
    "pass_count_figure",
    "signed_heatmap",
    "tradeoff_figure",
]


def graph_mermaid(nodes: Sequence[Mapping[str, Any]], edges: Sequence[tuple[int, int]]) -> str:
    """An autograd graph as mermaid text, from the rows `t14_autograd.graph_walk` returns.

    Unlike `viz.autograd_mermaid` this one also writes the tensors each node
    saved for backward into the node, because those are what a graph costs in
    memory. Leaves are drawn rounded, operations as boxes; edges point the way
    data flowed in the forward pass.
    """
    lines = ["flowchart BT"]
    for node in nodes:
        key = f"n{node['id']}"
        if node.get("leaf"):
            lines.append(f'    {key}(["{node["leaf"]}"])')
            continue
        label = str(node["name"])
        saved = node.get("saved") or {}
        if saved:
            kept = "<br/>".join(f"{name}: {what}" for name, what in saved.items())
            label += f"<br/><small>saves {kept}</small>"
        lines.append(f'    {key}["{label}"]')
    lines += [f"    n{src} --> n{dst}" for src, dst in edges]
    return "\n".join(lines)


def _layers(names: Sequence[str], edges: Sequence[tuple[str, str]]) -> dict[str, int]:
    """Column of each node: operations by longest path from a leaf, leaves right
    before their first consumer so that no arrow has to cross the whole figure."""
    parents: dict[str, list[str]] = {name: [] for name in names}
    children: dict[str, list[str]] = {name: [] for name in names}
    for src, dst in edges:
        parents[dst].append(src)
        children[src].append(dst)
    depth: dict[str, int] = {}

    def longest(name: str) -> int:
        if name not in depth:
            depth[name] = 1 + max((longest(p) for p in parents[name]), default=-1)
        return depth[name]

    for name in names:
        longest(name)
    for name in names:
        if not parents[name] and children[name]:
            depth[name] = min(depth[c] for c in children[name]) - 1
    return depth


def flow_figure(
    nodes: Sequence[Mapping[str, Any]], edges: Sequence[tuple[str, str]], title: str = ""
) -> Figure:
    """A small expression as boxes and arrows with the forward value and the
    gradient written on every node (`t14_autograd.gradient_flow`).

    Values are blue and gradients orange in every box, so the two passes can be
    read separately: blue left to right, orange right to left.
    """
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    names = [n["name"] for n in nodes]
    column = _layers(names, edges)
    rows: dict[int, list[str]] = {}
    for name in names:
        rows.setdefault(column[name], []).append(name)
    tallest = max(len(members) for members in rows.values())
    position = {}
    for col, members in rows.items():
        for i, name in enumerate(members):
            # Centre every column on the same horizontal line.
            position[name] = (col * 1.55, (len(members) - 1) / 2 - i)

    width, height = 1.25, 0.72
    fig = new_figure(max(6.0, 1.6 * len(rows) + 0.6), max(2.4, 1.15 * tallest + 0.9))
    ax = fig.subplots()
    for src, dst in edges:
        (x0, y0), (x1, y1) = position[src], position[dst]
        ax.add_patch(
            FancyArrowPatch(
                (x0 + width / 2, y0),
                (x1 - width / 2, y1),
                arrowstyle="-|>",
                mutation_scale=10,
                color="#777777",
                linewidth=1.0,
                shrinkA=1,
                shrinkB=1,
            )
        )
    for node in nodes:
        x, y = position[node["name"]]
        leaf = node["op"] == "leaf"
        ax.add_patch(
            FancyBboxPatch(
                (x - width / 2, y - height / 2),
                width,
                height,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor="#F3F8FC" if leaf else "#FFFFFF",
                edgecolor=PALETTE[0] if leaf else "#555555",
                linewidth=1.4 if leaf else 1.0,
            )
        )
        ax.text(x, y + 0.2, node["name"], ha="center", va="center", fontsize=8.5, fontweight="bold")
        ax.text(
            x,
            y - 0.02,
            f"value {node['value']:.4g}",
            ha="center",
            va="center",
            fontsize=8,
            color=PALETTE[0],
        )
        ax.text(
            x,
            y - 0.22,
            f"grad {node['grad']:.4g}",
            ha="center",
            va="center",
            fontsize=8,
            color=PALETTE[3],
        )
    xs = [p[0] for p in position.values()]
    ys = [p[1] for p in position.values()]
    ax.set_xlim(min(xs) - width / 2 - 0.1, max(xs) + width / 2 + 0.1)
    ax.set_ylim(min(ys) - height / 2 - 0.15, max(ys) + height / 2 + 0.15)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(
        title or "blue: value from the forward pass  ·  orange: d loss / d node from backward",
        fontsize=9,
    )
    return fig


def curves(
    x: Sequence[float],
    series: Mapping[str, Sequence[float]],
    xlabel: str = "x",
    ylabel: str = "",
    title: str = "",
    points: Mapping[str, tuple[Sequence[float], Sequence[float]]] | None = None,
    logx: bool = False,
    logy: bool = False,
    dashed: Sequence[str] = (),
) -> Figure:
    """Several functions of the same x, with optional scattered points on top.

    `viz.line_chart` assumes a step axis; derivative curves, estimator
    comparisons and ensemble predictions need a real x axis, markers for data
    and a dashed style for reference lines, hence this variant.
    """
    fig = new_figure(6.4, 3.6)
    ax = fig.subplots()
    for i, (name, values) in enumerate(series.items()):
        ax.plot(
            list(x),
            list(values),
            label=name,
            color=PALETTE[i % len(PALETTE)],
            linewidth=1.8,
            linestyle="--" if name in dashed else "-",
        )
    for name, (px, py) in (points or {}).items():
        ax.scatter(list(px), list(py), s=14, color="#333333", label=name, zorder=3)
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    entries = len(series) + len(points or {})
    if entries > 4:
        # Many curves leave no empty corner: put the legend beside the axes
        # instead of on top of the data.
        ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    elif entries > 1:
        ax.legend(frameon=False, fontsize=8)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def _draw_signed(ax, fig: Figure, data, limit: float, title: str, annotate: bool) -> None:
    image = ax.imshow(data, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    rows, cols = data.shape
    if annotate:
        for r in range(rows):
            for c in range(cols):
                value = float(data[r, c])
                ax.text(
                    c,
                    r,
                    "0" if value == 0 else f"{value:.2g}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if abs(value) > 0.6 * limit else "black",
                )
    else:
        fig.colorbar(image, ax=ax, shrink=0.8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9)


def signed_heatmap(
    matrix: torch.Tensor,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    blocks: Sequence[int] = (),
) -> Figure:
    """A Jacobian or Hessian with a diverging color scale centred on zero.

    The sign of a derivative matters and zero is a meaningful value (no
    dependence), so white is pinned to zero instead of to the middle of the data
    range as a sequential colormap would do. `blocks` are the sizes of
    consecutive groups of rows and columns (for example the parameter counts of
    each layer of a Hessian); thin lines are drawn between the groups.
    """
    data = to_numpy(matrix.reshape(matrix.shape[0], -1) if matrix.ndim > 1 else matrix[None])
    rows, cols = data.shape
    limit = float(abs(data).max()) or 1.0
    fig = new_figure(min(1.6 + 0.55 * cols, 8.0), min(1.2 + 0.45 * rows, 6.5))
    ax = fig.subplots()
    _draw_signed(ax, fig, data, limit, title, annotate=rows * cols <= 100)
    edge = 0
    for size in list(blocks)[:-1]:
        edge += size
        ax.axhline(edge - 0.5, color="#333333", linewidth=0.8)
        ax.axvline(edge - 0.5, color="#333333", linewidth=0.8)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8)
    return fig


def matrix_pair(matrices: Mapping[str, torch.Tensor], title: str = "") -> Figure:
    """Two or three matrices side by side on one shared diverging color scale.

    Sharing the scale is the point: a wrong Jacobian next to the right one must
    look different because its numbers differ, not because each panel was
    normalised on its own.
    """
    arrays = {
        name: to_numpy(m.reshape(m.shape[0], -1) if m.ndim > 1 else m[None])
        for name, m in matrices.items()
    }
    limit = max(float(abs(a).max()) for a in arrays.values()) or 1.0
    rows, cols = next(iter(arrays.values())).shape
    fig = new_figure(min((0.9 + 0.5 * cols) * len(arrays) + 0.4, 11.0), min(1.3 + 0.45 * rows, 6.5))
    axes = fig.subplots(1, len(arrays), squeeze=False)[0]
    for ax, (name, data) in zip(axes, arrays.items(), strict=True):
        _draw_signed(ax, fig, data, limit, name, annotate=data.size <= 64)
    if title:
        fig.suptitle(title, fontsize=10)
    return fig


def grouped_bars(
    groups: Mapping[str, Sequence[float]],
    labels: Sequence[str] | None = None,
    xlabel: str = "",
    ylabel: str = "",
    title: str = "",
) -> Figure:
    """Bars for several series over the same items, e.g. per-sample gradient
    norms computed by two methods: equal heights show the methods agree."""
    count = len(next(iter(groups.values())))
    labels = list(labels) if labels is not None else [str(i) for i in range(count)]
    fig = new_figure(max(4.5, 0.42 * count * len(groups) + 1.6), 3.2)
    ax = fig.subplots()
    width = 0.8 / len(groups)
    for i, (name, values) in enumerate(groups.items()):
        offsets = [j - 0.4 + width * (i + 0.5) for j in range(count)]
        ax.bar(offsets, list(values), width=width, label=name, color=PALETTE[i % len(PALETTE)])
    ax.set_xticks(range(count), labels, fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    if len(groups) > 1:
        ax.legend(frameon=False, fontsize=8)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def pass_count_figure(rows: Sequence[Mapping[str, Any]], title: str = "") -> Figure:
    """Passes needed for a full Jacobian by forward and by reverse mode.

    `rows` hold "inputs", "outputs", "forward passes", "reverse passes" (from
    `t16_forward_ad.mode_cost`). Bars are grouped per function shape so the
    crossover (forward wins when inputs < outputs) is visible at a glance.
    """
    labels = [f"{r['inputs']} in → {r['outputs']} out" for r in rows]
    fig = grouped_bars(
        {
            "forward mode (one pass per input)": [r["forward passes"] for r in rows],
            "reverse mode (one pass per output)": [r["reverse passes"] for r in rows],
        },
        labels=labels,
        ylabel="passes for the full Jacobian",
        title=title,
    )
    fig.axes[0].tick_params(axis="x", labelrotation=20)
    return fig


def tradeoff_figure(rows: Sequence[Mapping[str, Any]], current: int | None = None) -> Figure:
    """Memory against compute for gradient checkpointing, one point per segment count.

    `rows` hold "segments", "kilobytes held" and "layer executions" (from
    `t18_checkpoint.segment_sweep`). Two panels share the x axis because the two
    quantities have different units; a dual y axis would invite comparing
    heights that mean nothing.
    """
    xs = [str(r["segments"]) for r in rows]
    fig = new_figure(7.2, 3.2)
    left, right = fig.subplots(1, 2)
    panels = (
        (left, "kilobytes held", "activation memory held for backward (kB)", PALETTE[0]),
        (right, "layer executions", "layer executions, forward + recompute", PALETTE[1]),
    )
    for ax, key, label, color in panels:
        values = [r[key] for r in rows]
        bars = ax.bar(xs, values, color=color)
        if current is not None:
            for bar, row in zip(bars, rows, strict=True):
                # The slider's choice stays fully opaque; the rest steps back.
                bar.set_alpha(1.0 if row["segments"] == current else 0.45)
        ax.set_xlabel("segments (0 = no checkpointing)")
        ax.set_title(label, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, max(values) * 1.12)
    return fig
