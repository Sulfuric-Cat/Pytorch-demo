"""Figures for core/32 to core/38: compile, export, fx, ONNX, AOTInductor, custom operators.

Same rules as `viz.common`: take plain data, return a matplotlib `Figure` (from
`new_figure`) or diagram text, never import marimo, never use pyplot state.
"""

from __future__ import annotations

import textwrap
from collections.abc import Mapping, Sequence
from typing import Any

from matplotlib.figure import Figure

from torch_tour.viz.common import PALETTE, new_figure

__all__ = [
    "check_matrix",
    "dispatch_mermaid",
    "fx_mermaid",
    "grouped_bars",
    "ops_and_sizes",
    "stacked_counts",
]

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


def ops_and_sizes(
    counts: Mapping[str, Mapping[str, int]],
    sizes: Mapping[str, float],
    size_label: str = "serialized size (kB)",
    title: str = "",
) -> Figure:
    """An operator histogram per variant, with the size of each variant beside it.

    `counts` maps a variant (for example "optimize=False") to `{operator: count}`;
    `sizes` maps the same variants to one number each. Both panels use the same
    color per variant, so a bar on the right belongs to the bars of that color
    on the left.
    """
    variants = list(counts)
    operators = list(dict.fromkeys(op for ops in counts.values() for op in ops))
    fig = new_figure(8.0, max(2.8, 0.9 + 0.14 * len(operators) * max(len(variants), 1)))
    left, right = fig.subplots(1, 2, width_ratios=(3, 1.3))
    height = 0.8 / max(len(variants), 1)
    for j, variant in enumerate(variants):
        ys = [i + (j - (len(variants) - 1) / 2) * height for i in range(len(operators))]
        values = [counts[variant].get(op, 0) for op in operators]
        bars = left.barh(
            ys, values, height=height * 0.92, label=variant, color=PALETTE[j % len(PALETTE)]
        )
        # A zero count is the interesting case (the optimizer removed the
        # operator), so it is written out rather than left as an empty gap.
        left.bar_label(bars, labels=[str(v) for v in values], fontsize=6, padding=2)
    left.set_yticks(range(len(operators)), operators, fontsize=8)
    left.invert_yaxis()
    left.set_xlabel("number of nodes")
    left.xaxis.get_major_locator().set_params(integer=True)
    left.spines[["top", "right"]].set_visible(False)
    if len(variants) > 1:
        left.legend(frameon=False, fontsize=8, loc="lower right")
    names = list(sizes)
    values = [float(sizes[name]) for name in names]
    colors = [
        PALETTE[variants.index(n) % len(PALETTE)] if n in variants else PALETTE[0] for n in names
    ]
    bars = right.bar(range(len(names)), values, color=colors)
    right.bar_label(bars, labels=[f"{v:.3g}" for v in values], fontsize=7, padding=2)
    # Variant names are long ("optimize=True (default)"): wrap them onto lines.
    wrapped = [textwrap.fill(str(n).replace("=", "= "), 14, break_long_words=False) for n in names]
    right.set_xticks(range(len(names)), wrapped, fontsize=7)
    right.set_ylabel(size_label)
    right.spines[["top", "right"]].set_visible(False)
    if title:
        fig.suptitle(title, fontsize=10)
    return fig


# Pass, fail and "not run" need colors that read as such, and are told apart
# by more than hue: each cell also carries its word.
_VERDICT_COLORS = {"pass": PALETTE[2], "fail": PALETTE[3], "n/a": PALETTE[7]}


def check_matrix(
    results: Mapping[str, Mapping[str, str]], title: str = "", column_width: float = 1.15
) -> Figure:
    """A grid of check results: one row per subject, one column per check.

    `results` maps a row name to `{check: verdict}`, where a verdict is "pass",
    "fail" or "n/a". Used for torch.library.opcheck on several operators.
    """
    from matplotlib.patches import Rectangle

    rows = list(results)
    columns = list(dict.fromkeys(c for checks in results.values() for c in checks))
    fig = new_figure(2.4 + column_width * len(columns), 1.3 + 0.42 * len(rows))
    ax = fig.subplots()
    for r, row in enumerate(rows):
        for c, column in enumerate(columns):
            verdict = results[row].get(column, "n/a")
            color = _VERDICT_COLORS.get(verdict, "#FFFFFF")
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor=color, edgecolor="white", alpha=0.6))
            ax.text(c + 0.5, r + 0.5, verdict, ha="center", va="center", fontsize=8)
    ax.set_xlim(0, len(columns))
    ax.set_ylim(len(rows), 0)
    labels = [textwrap.fill(c.replace("_", " "), 14) for c in columns]
    ax.set_xticks([i + 0.5 for i in range(len(columns))], labels, fontsize=8)
    ax.xaxis.tick_top()
    ax.set_yticks([i + 0.5 for i in range(len(rows))], rows, fontsize=8)
    ax.tick_params(length=0)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    if title:
        ax.set_xlabel(title, fontsize=10)
    return fig


# The path of one operator call, from the Python function to the kernel, with
# the torch.library function that plugs into each stop. Dispatch keys are
# visited from the top down; each layer does its work and passes the call on.
_DISPATCH_LAYERS = (
    ("python", "torch function called from Python", "__torch_function__ (torch.overrides)"),
    ("vmap", "vmap (FuncTorchBatched key)", "register_vmap"),
    ("autocast", "Autocast (AutocastCPU, AutocastCUDA, ...)", "register_autocast"),
    ("autograd", "Autograd (AutogradCPU, ...)", "register_autograd"),
    ("dispatch", "Python key: TorchDispatchMode, tensor subclasses", "register_torch_dispatch"),
    ("fake", "FakeTensor / Meta (torch.compile, torch.export)", "register_fake"),
    ("kernel", "Backend kernel (CPU, CUDA, ...)", "custom_op body, register_kernel"),
)


def dispatch_mermaid(registered: Sequence[str] = ()) -> str:
    """The layers an operator call passes through, as a mermaid flowchart.

    `registered` names the layers (python, vmap, autocast, autograd, dispatch,
    fake, kernel) that have a registration; they are drawn in color, the others
    grey. FakeTensor and the backend kernel are alternatives: tracing uses the
    first, a real call the second.
    """
    lines = ["flowchart TB"]
    for key, layer, api in _DISPATCH_LAYERS:
        lines.append(f'    {key}["{_label(layer)}<br/><i>{_label(api)}</i>"]:::{_css(key)}')
    lines += [
        "    python -->|enters the dispatcher| vmap",
        "    vmap --> autocast",
        "    autocast --> autograd",
        "    autograd --> dispatch",
        "    dispatch -->|tracing| fake",
        "    dispatch -->|real tensors| kernel",
    ]
    for key, _, _ in _DISPATCH_LAYERS:
        color = PALETTE[2] if key in registered else PALETTE[7]
        lines.append(f"    classDef {_css(key)} fill:{color}55,stroke:#555,color:#000")
    return "\n".join(lines)
