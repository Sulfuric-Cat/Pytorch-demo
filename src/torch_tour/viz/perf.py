"""Figures for core/39 to core/42 and core/48 to core/50: profiler, benchmarks, devices, multiprocessing, utilities.

Same rules as `viz.common`: take plain data, return a matplotlib `Figure` (from
`new_figure`) or diagram text, never import marimo, never use pyplot state.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from matplotlib.figure import Figure

from torch_tour.viz.common import PALETTE, new_figure

__all__ = [
    "capability_grid",
    "dot_to_mermaid",
    "grouped_bars",
    "interval_chart",
    "memory_steps",
    "profiler_timeline",
    "scatter_chart",
    "schedule_strip",
    "stat_windows",
    "tolerance_chart",
]

_INK = "#333333"  # text and axis color: labels never wear a series color
_GRID = "#DDDDDD"


def _quiet(ax, grid: str = "x") -> None:
    """Recessive axes: the data should be the darkest thing in the plot."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#999999")
    ax.tick_params(colors=_INK, labelsize=8)
    if grid:
        ax.grid(axis=grid, color=_GRID, linewidth=0.6)
        ax.set_axisbelow(True)


def _plain_log_ticks(axis) -> None:
    """Write log-axis ticks as 2, 5, 10, 200 instead of 2 x 10^0: easier to read
    when the range spans only a decade or two."""
    from matplotlib.ticker import FuncFormatter, LogLocator

    axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    axis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:g}"))
    axis.set_minor_formatter(FuncFormatter(lambda value, _pos: ""))


def profiler_timeline(
    events: Sequence[Mapping[str, Any]], title: str = "", label_min_fraction: float = 0.045
) -> Figure:
    """Profiler events as a flame chart: time runs right, callees sit below their caller.

    Each event needs "name", "start ms", "duration ms", "depth" and "kind". Bars
    are colored by kind (a legend names them); a bar is labeled only when its
    name fits, so the wide (expensive) events are the ones that can be read.
    """
    kinds = list(dict.fromkeys(e["kind"] for e in events))
    color = {kind: PALETTE[i % len(PALETTE)] for i, kind in enumerate(kinds)}
    depth = max((e["depth"] for e in events), default=0) + 1
    end = max((e["start ms"] + e["duration ms"] for e in events), default=1.0) or 1.0
    width = 9.0
    fig = new_figure(width, 0.9 + 0.42 * depth)
    ax = fig.subplots()
    for e in events:
        ax.barh(
            e["depth"],
            e["duration ms"],
            left=e["start ms"],
            height=0.82,
            color=color[e["kind"]],
            alpha=0.8,
            # A thin surface-colored edge keeps neighbouring bars apart.
            edgecolor="white",
            linewidth=0.6,
        )
        fraction = e["duration ms"] / end
        if fraction >= label_min_fraction:
            # About 1.25 characters fit per percent of the axis at this font size.
            room = int(fraction * 100 * 1.25)
            name = e["name"].removeprefix("aten::")
            text = name if len(name) <= room else name[: max(room - 1, 1)] + "…"
            ax.text(
                e["start ms"] + e["duration ms"] / 2,
                e["depth"],
                text,
                ha="center",
                va="center",
                fontsize=7,
                color="black",
                clip_on=True,
            )
    ax.set_xlim(0, end)
    ax.set_ylim(depth - 0.5, -0.5)  # depth 0 on top, like a trace viewer
    ax.set_yticks(range(depth), [f"depth {d}" for d in range(depth)])
    ax.set_xlabel("time since the first event (ms)", fontsize=9, color=_INK)
    _quiet(ax, grid="x")
    ax.tick_params(axis="y", length=0)
    handles = [_patch(color[kind], kind) for kind in kinds]
    ax.legend(
        handles=handles,
        frameon=False,
        fontsize=8,
        ncols=len(kinds),
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
    )
    if title:
        ax.set_title(title, fontsize=10, loc="right", color=_INK)
    return fig


def _patch(color: str, label: str):
    from matplotlib.patches import Patch

    return Patch(facecolor=color, alpha=0.8, label=label)


def schedule_strip(actions: Sequence[str], title: str = "") -> Figure:
    """One cell per training step, colored and lettered by what the profiler did there."""
    order = ["NONE", "WARMUP", "RECORD", "RECORD_AND_SAVE"]
    # Gray for "nothing happens"; the three active states get hues.
    colors = {
        "NONE": "#DDDDDD",
        "WARMUP": PALETTE[1],
        "RECORD": PALETTE[0],
        "RECORD_AND_SAVE": PALETTE[3],
    }
    short = {"NONE": "", "WARMUP": "warm", "RECORD": "rec", "RECORD_AND_SAVE": "save"}
    n = len(actions)
    fig = new_figure(max(4.5, min(0.55 * n + 1.0, 11.0)), 1.5)
    ax = fig.subplots()
    for i, action in enumerate(actions):
        ax.barh(0, 0.94, left=i + 0.03, height=0.8, color=colors.get(action, "#DDDDDD"))
        if n <= 24:
            ax.text(i + 0.5, 0, short.get(action, action), ha="center", va="center", fontsize=7)
    ax.set_xlim(0, max(n, 1))
    ax.set_ylim(-0.5, 0.5)
    ax.set_yticks([])
    stride = max(1, n // 16)
    ticks = list(range(0, n, stride))
    ax.set_xticks([t + 0.5 for t in ticks], [str(t + 1) for t in ticks])
    ax.set_xlabel("training step", fontsize=9, color=_INK)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(colors=_INK, labelsize=8, length=0)
    used = [a for a in order if a in actions]
    ax.legend(
        handles=[_patch(colors[a], a) for a in used],
        frameon=False,
        fontsize=7.5,
        ncols=len(used),
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
    )
    if title:
        ax.set_title(title, fontsize=10, loc="right", color=_INK)
    return fig


def memory_steps(
    series: Mapping[str, Sequence[tuple[float, float]]],
    xlabel: str = "time (ms)",
    ylabel: str = "live bytes",
    title: str = "",
    unit: float = 1024.0,
    unit_name: str = "KiB",
) -> Figure:
    """Memory in use over time as a step curve (memory changes at events, not between them).

    `series` maps a name to (x, bytes) points; values are shown in `unit_name`.
    """
    fig = new_figure(6.4, 3.4)
    ax = fig.subplots()
    for i, (name, points) in enumerate(series.items()):
        xs = [0.0] + [p[0] for p in points]
        ys = [0.0] + [p[1] / unit for p in points]
        color = PALETTE[i % len(PALETTE)]
        ax.step(xs, ys, where="post", color=color, linewidth=2, label=name)
        if ys:
            peak = max(range(len(ys)), key=lambda j: ys[j])
            ax.plot(xs[peak], ys[peak], "o", color=color, markersize=6, markeredgecolor="white")
            ax.annotate(
                f"peak {ys[peak]:,.0f} {unit_name}",
                (xs[peak], ys[peak]),
                textcoords="offset points",
                xytext=(6, 5),
                fontsize=8,
                color=_INK,
            )
    ax.set_xlabel(xlabel, fontsize=9, color=_INK)
    ax.set_ylabel(f"{ylabel} ({unit_name})", fontsize=9, color=_INK)
    ax.set_ylim(bottom=0)
    ax.margins(y=0.18)
    _quiet(ax, grid="y")
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=8)
    if title:
        ax.set_title(title, fontsize=10, color=_INK)
    return fig


def grouped_bars(
    names: Sequence[str],
    groups: Mapping[str, Sequence[float]],
    xlabel: str = "",
    title: str = "",
    logx: bool = False,
) -> Figure:
    """Horizontal bars, one row per name and one bar per group, on a shared axis.

    Used for "self versus total time" and for "variant A versus variant B". With
    a single group it is a plain ranked bar chart.
    """
    rows, count = len(names), len(groups)
    fig = new_figure(6.6, 0.9 + rows * (0.14 * count + 0.12))
    ax = fig.subplots()
    height = 0.8 / count
    for g, (group, values) in enumerate(groups.items()):
        ys = [r - 0.4 + height * (g + 0.5) for r in range(rows)]
        ax.barh(ys, list(values), height=height * 0.9, color=PALETTE[g % len(PALETTE)], label=group)
    ax.set_yticks(range(rows), [n if len(n) <= 34 else n[:33] + "…" for n in names])
    ax.invert_yaxis()
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel, fontsize=9, color=_INK)
    _quiet(ax, grid="x")
    ax.tick_params(axis="y", length=0)
    if count > 1:
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    if title:
        ax.set_title(title, fontsize=10, color=_INK)
    return fig


def interval_chart(
    rows: Sequence[Mapping[str, Any]],
    label: str = "name",
    mid: str = "median",
    low: str = "low",
    high: str = "high",
    xlabel: str = "",
    title: str = "",
    logx: bool = False,
) -> Figure:
    """A dot per row at `mid` with a line from `low` to `high`.

    For timings the line is the interquartile range: a single number hides
    whether two measurements really differ or just overlap in their noise.
    """
    fig = new_figure(6.4, 0.9 + 0.36 * len(rows))
    ax = fig.subplots()
    for i, row in enumerate(rows):
        ax.plot([row[low], row[high]], [i, i], color=PALETTE[0], linewidth=2, alpha=0.6)
        ax.plot(row[mid], i, "o", color=PALETTE[0], markersize=7, markeredgecolor="white")
    ax.set_yticks(range(len(rows)), [str(r[label]) for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    if logx:
        ax.set_xscale("log")
    else:
        ax.set_xlim(left=0)
    ax.set_xlabel(xlabel, fontsize=9, color=_INK)
    _quiet(ax, grid="x")
    ax.tick_params(axis="y", length=0)
    if title:
        ax.set_title(title, fontsize=10, color=_INK)
    return fig


def scatter_chart(
    series: Mapping[str, Sequence[tuple[float, float]]],
    xlabel: str = "",
    ylabel: str = "",
    title: str = "",
    logx: bool = False,
    logy: bool = False,
) -> Figure:
    """Points per named series, for "time against problem size" plots."""
    fig = new_figure(6.0, 3.6)
    ax = fig.subplots()
    for i, (name, points) in enumerate(series.items()):
        ax.scatter(
            [p[0] for p in points],
            [p[1] for p in points],
            s=30,
            color=PALETTE[i % len(PALETTE)],
            edgecolors="white",
            linewidths=0.6,
            label=name,
            alpha=0.9,
        )
    if logx:
        ax.set_xscale("log")
        _plain_log_ticks(ax.xaxis)
    if logy:
        ax.set_yscale("log")
        _plain_log_ticks(ax.yaxis)
    ax.set_xlabel(xlabel, fontsize=9, color=_INK)
    ax.set_ylabel(ylabel, fontsize=9, color=_INK)
    _quiet(ax, grid="both")
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=8)
    if title:
        ax.set_title(title, fontsize=10, color=_INK)
    return fig


def tolerance_chart(
    rows: Sequence[Mapping[str, Any]], rtol: float, atol: float, title: str = ""
) -> Figure:
    """Where `assert_close` draws the line: allowed error against the size of the value.

    The allowed difference is `atol + rtol * |expected|`: flat near zero (atol
    rules) and proportional for large values (rtol rules). Each row is a pair
    with "expected", "difference" and "close".
    """
    fig = new_figure(6.0, 3.6)
    ax = fig.subplots()
    values = [abs(float(r["expected"])) for r in rows if float(r["expected"]) != 0]
    lo = min(values, default=1e-6) / 10
    hi = max(values, default=1.0) * 10
    steps = 200
    xs = [lo * (hi / lo) ** (i / (steps - 1)) for i in range(steps)]
    limit = [atol + rtol * x for x in xs]
    ax.plot(xs, limit, color=_INK, linewidth=1.5, label="allowed: atol + rtol·|expected|")
    ax.fill_between(xs, limit, [min(limit) / 100] * steps, color=PALETTE[2], alpha=0.12)
    for close, marker, color, name in (
        (True, "o", PALETTE[2], "passes"),
        (False, "X", PALETTE[3], "fails"),
    ):
        points = [r for r in rows if bool(r["close"]) is close and float(r["difference"]) > 0]
        if points:
            ax.scatter(
                [max(abs(float(r["expected"])), lo) for r in points],
                [float(r["difference"]) for r in points],
                marker=marker,
                s=46,
                color=color,
                edgecolors="white",
                linewidths=0.7,
                label=name,
                zorder=3,
            )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("|expected|", fontsize=9, color=_INK)
    ax.set_ylabel("|actual − expected|", fontsize=9, color=_INK)
    _quiet(ax, grid="both")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    if title:
        ax.set_title(title, fontsize=10, color=_INK)
    return fig


def dot_to_mermaid(dot: str, highlight: Mapping[str, str] | None = None, limit: int = 60) -> str:
    """Turn the edges of a Graphviz DOT digraph into mermaid flowchart text.

    torch.package prints its dependency graph as DOT; marimo renders mermaid
    without needing the Graphviz binary. `highlight` maps a node name to a class
    ("intern", "extern", "mock") that colors it.
    """
    edges = re.findall(r'"([^"]+)"\s*->\s*"([^"]+)"', dot)
    nodes = list(dict.fromkeys(re.findall(r'"([^"]+)"', dot)))
    ids = {name: f"n{i}" for i, name in enumerate(nodes[:limit])}
    lines = ["flowchart LR"]
    for name, node_id in ids.items():
        # Angle brackets (package mangling prefixes) would be read as HTML.
        label = name.replace("<", "‹").replace(">", "›")
        kind = (highlight or {}).get(name)
        lines.append(f'    {node_id}["{label}"]' + (f":::{kind}" if kind else ""))
    for src, dst in edges:
        if src in ids and dst in ids:
            lines.append(f"    {ids[src]} --> {ids[dst]}")
    lines += [
        "    classDef intern fill:#cfe8f5,stroke:#0072B2,color:#111",
        "    classDef extern fill:#eeeeee,stroke:#999999,color:#111",
        "    classDef mock fill:#fbe3cf,stroke:#D55E00,color:#111",
    ]
    return "\n".join(lines)


def capability_grid(families: Mapping[str, Mapping[str, bool]], title: str = "") -> Figure:
    """Named yes/no features in rows by family: filled and ticked when supported,
    outlined and crossed when not, so the state never depends on color alone."""
    from matplotlib.patches import FancyBboxPatch

    rows = list(families.items())
    columns = max((len(items) for _, items in rows), default=1)
    fig = new_figure(1.6 + 1.05 * columns, 0.5 + 0.5 * len(rows))
    ax = fig.subplots()
    for r, (_family, items) in enumerate(rows):
        for c, (name, supported) in enumerate(items.items()):
            box = FancyBboxPatch(
                (c + 0.05, r + 0.14),
                0.9,
                0.72,
                boxstyle="round,pad=0,rounding_size=0.08",
                facecolor=PALETTE[0] if supported else "white",
                edgecolor=PALETTE[0] if supported else "#999999",
                alpha=0.85 if supported else 1.0,
                linewidth=1.0,
            )
            ax.add_patch(box)
            ax.text(
                c + 0.5,
                r + 0.5,
                ("✓ " if supported else "✗ ") + name,
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if supported else "#555555",
            )
    ax.set_xlim(0, columns)
    ax.set_ylim(len(rows), 0)
    ax.set_yticks([r + 0.5 for r in range(len(rows))], [family for family, _ in rows], fontsize=9)
    ax.set_xticks([])
    ax.tick_params(length=0, colors=_INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=10, color=_INK)
    return fig


def stat_windows(
    samples: Sequence[Mapping[str, float]],
    windows: Sequence[Mapping[str, float]],
    title: str = "",
) -> Figure:
    """Raw values against the windows a `torch.monitor.Stat` summarized them into.

    `samples` have "t ms" and "value"; `windows` have "start ms", "end ms",
    "mean", "min" and "max". Each window is a band from min to max with its
    mean as a line, so one can see how much detail a window throws away.
    """
    fig = new_figure(7.0, 3.4)
    ax = fig.subplots()
    ax.scatter(
        [s["t ms"] for s in samples],
        [s["value"] for s in samples],
        s=12,
        color="#999999",
        label="added values",
        zorder=2,
    )
    for i, w in enumerate(windows):
        span = (w["start ms"], w["end ms"])
        ax.fill_between(
            span,
            [w["min"]] * 2,
            [w["max"]] * 2,
            color=PALETTE[0],
            alpha=0.15,
            linewidth=0,
            label="window min to max" if i == 0 else None,
        )
        ax.plot(
            span,
            [w["mean"]] * 2,
            color=PALETTE[0],
            linewidth=2,
            label="window mean" if i == 0 else None,
            zorder=3,
        )
        # The moment the window was logged: the first add() after it expired,
        # or the Stat being destroyed.
        ax.axvline(w["end ms"], color=_GRID, linewidth=0.8, zorder=1)
    ax.set_xlabel("time since the Stat was created (ms)", fontsize=9, color=_INK)
    ax.set_ylabel("value", fontsize=9, color=_INK)
    _quiet(ax, grid="y")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    if title:
        ax.set_title(title, fontsize=10, color=_INK)
    return fig
