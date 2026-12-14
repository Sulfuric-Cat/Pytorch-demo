"""Figures for core/32 to core/38: compile, export, fx, ONNX, AOTInductor, custom operators.

Same rules as `viz.common`: take plain data, return a matplotlib `Figure` (from
`new_figure`) or diagram text, never import marimo, never use pyplot state.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from matplotlib.figure import Figure

from torch_tour.viz.common import PALETTE, new_figure

__all__ = ["fx_mermaid", "grouped_bars", "stacked_counts"]

# One mermaid node shape and color per fx opcode, so the kind of a node can be
# read from its outline as well as from its color.
_SHAPES = {
    "placeholder": ('(["', '"])'),
    "get_attr": ('[("', '")]'),
    "call_function": ('["', '"]'),
    "call_method": ('[/"', '"/]'),
    "call_module": ('[["', '"]]'),
    "output": ('(["', '"])'),
}
_KIND_COLORS = {
    "placeholder": PALETTE[5],
    "get_attr": PALETTE[6],
    "call_function": "#FFFFFF",
    "call_method": "#EEEEEE",
    "call_module": PALETTE[1],
    "output": PALETTE[2],
    # Extra kinds used by the export diagram: where a placeholder's value comes from.
    "parameter": PALETTE[1],
    "buffer": PALETTE[6],
    "constant": PALETTE[4],
    "user input": PALETTE[5],
}


def _label(text: str) -> str:
    # Mermaid labels are quoted; quotes and angle brackets inside would end the
    # label or be read as HTML.
    return str(text).replace('"', "'").replace("<", "‹").replace(">", "›")


def fx_mermaid(
    rows: Sequence[Mapping[str, Any]],
    direction: str = "TB",
    limit: int = 60,
    kinds: Mapping[str, str] | None = None,
) -> str:
    """An fx graph as mermaid flowchart text.

    `rows` has one mapping per node with the keys `name`, `op`, `target` and
    `inputs` (names of the nodes it reads). An optional `shape` or `note` is
    written as a third line. `kinds` can override the color class of a node by
    name, for example to tell parameters from user inputs in an exported program.
    Graphs longer than `limit` nodes are cut, with a note saying so.
    """
    kinds = kinds or {}
    shown = list(rows)[:limit]
    names = {row["name"] for row in shown}
    ids = {row["name"]: f"n{i}" for i, row in enumerate(shown)}
    lines = [f"flowchart {direction}"]
    used: set[str] = set()
    for row in shown:
        op = row["op"]
        kind = kinds.get(row["name"], op)
        used.add(kind)
        left, right = _SHAPES.get(op, _SHAPES["call_function"])
        parts = [str(row["name"])]
        # A placeholder's target is its own name; repeating it adds nothing.
        if op not in ("placeholder", "output") and row.get("target"):
            parts.append(str(row["target"]))
        elif kind != op:
            parts.append(kind)
        extra = row.get("shape") or row.get("note")
        if extra:
            parts.append(str(extra))
        label = "<br/>".join(_label(p) for p in parts)
        lines.append(f"    {ids[row['name']]}{left}{label}{right}:::{_css(kind)}")
    for row in shown:
        for source in dict.fromkeys(row.get("inputs", ())):
            if source in names:
                lines.append(f"    {ids[source]} --> {ids[row['name']]}")
    if len(rows) > limit:
        lines.append(f'    more(["... {len(rows) - limit} more nodes"])')
    for kind in sorted(used):
        color = _KIND_COLORS.get(kind, "#FFFFFF")
        lines.append(f"    classDef {_css(kind)} fill:{color}66,stroke:#555,color:#000")
    return "\n".join(lines)


def _css(kind: str) -> str:
    return "k_" + "".join(ch if ch.isalnum() else "_" for ch in kind)


def grouped_bars(
    groups: Mapping[str, Mapping[str, float]],
    ylabel: str = "",
    title: str = "",
    logy: bool = False,
    annotate: bool = True,
) -> Figure:
    """Bars for several series side by side within each group.

    `groups` maps a group label (one cluster on the x axis) to `{series: value}`.
    Used for eager versus compiled timings and for before/after operator counts.
    """
    labels = list(groups)
    series = list(dict.fromkeys(name for values in groups.values() for name in values))
    fig = new_figure(max(4.5, 1.1 * len(labels) * max(len(series), 2) * 0.6 + 2.0), 3.4)
    ax = fig.subplots()
    width = 0.8 / max(len(series), 1)
    for j, name in enumerate(series):
        xs = [i + (j - (len(series) - 1) / 2) * width for i in range(len(labels))]
        heights = [float(groups[label].get(name, 0.0)) for label in labels]
        bars = ax.bar(xs, heights, width=width * 0.92, label=name, color=PALETTE[j % len(PALETTE)])
        if annotate:
            texts = [f"{h:.3g}" for h in heights]
            ax.bar_label(bars, labels=texts, fontsize=7, padding=2)
    ax.set_xticks(range(len(labels)), labels, fontsize=8)
    ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def stacked_counts(
    columns: Mapping[str, Mapping[str, int]], xlabel: str = "", title: str = ""
) -> Figure:
    """Horizontal bars of operator counts, one row per operator, one color per column.

    `columns` maps a stage name (for example "exported", "core ATen") to
    `{operator: count}`. Operators missing from a stage count as zero, which is
    the point: decomposition makes some rows vanish and others appear.
    """
    stages = list(columns)
    operators = list(dict.fromkeys(op for counts in columns.values() for op in counts))
    fig = new_figure(6.4, 0.9 + 0.3 * len(operators) * max(1, len(stages)) * 0.6 + 0.4)
    ax = fig.subplots()
    height = 0.8 / max(len(stages), 1)
    for j, stage in enumerate(stages):
        ys = [i + (j - (len(stages) - 1) / 2) * height for i in range(len(operators))]
        values = [columns[stage].get(op, 0) for op in operators]
        ax.barh(ys, values, height=height * 0.92, label=stage, color=PALETTE[j % len(PALETTE)])
    ax.set_yticks(range(len(operators)), operators, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel or "number of nodes")
    # Counts are whole numbers; fractional ticks would suggest otherwise.
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.spines[["top", "right"]].set_visible(False)
    if len(stages) > 1:
        ax.legend(frameon=False, fontsize=8)
    if title:
        ax.set_title(title, fontsize=10)
    return fig
