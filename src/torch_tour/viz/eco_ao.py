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
    "delegation_mermaid",
    "error_maps",
    "event_timeline",
    "memory_timeline",
    "number_lines",
    "observer_ranges",
    "per_row_lines",
    "pruning_masks",
    "scorecard",
    "sparsity_curves",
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
    ax.legend(frameon=False, fontsize=8, loc="center right")
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def pruning_masks(
    channel_norms: torch.Tensor, masks: Mapping[str, torch.Tensor], loud: int = 0
) -> Figure:
    """Input-channel activity above two keep/prune masks of the same layer.

    Columns are input channels, so a column of the masks lines up with its bar:
    a method that respects activity keeps whole columns under tall bars.
    """
    fig = new_figure(6.4, 1.4 + 1.6 * len(masks))
    axes = fig.subplots(len(masks) + 1, 1, sharex=True, height_ratios=(1.2, *([2] * len(masks))))
    norms = to_numpy(channel_norms)
    colors = [PALETTE[3] if i < loud else PALETTE[0] for i in range(len(norms))]
    axes[0].bar(range(len(norms)), norms, color=colors, width=0.8)
    # Log scale: the loud channels would otherwise flatten all the others.
    axes[0].set_yscale("log")
    axes[0].set_ylabel("‖x‖² per\ninput channel", fontsize=7)
    axes[0].spines[["top", "right"]].set_visible(False)
    from matplotlib.colors import ListedColormap

    cmap = ListedColormap(["#FFFFFF", PALETTE[0]])
    for ax, (name, mask) in zip(axes[1:], masks.items(), strict=True):
        m = to_numpy(mask)
        ax.imshow(m, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        ax.set_ylabel("output", fontsize=7)
        ax.set_title(f"{name}: blue = kept ({float(mask.mean()):.0%})", fontsize=8)
        ax.set_yticks([])
    axes[-1].set_xlabel("input channel")
    return fig


def sparsity_curves(
    levels: Sequence[float],
    curves: Mapping[str, Sequence[float]],
    points: Mapping[str, float] | None = None,
    ylabel: str = "test accuracy",
) -> Figure:
    """Accuracy against the fraction of zeroed weights, with 2:4 results as markers at 50%."""
    fig = new_figure(6.0, 3.6)
    ax = fig.subplots()
    for i, (name, values) in enumerate(curves.items()):
        ax.plot(list(levels), list(values), marker="o", color=PALETTE[i], label=name)
    markers = ("s", "D", "^", "v")
    for j, (name, value) in enumerate((points or {}).items()):
        ax.scatter(
            [0.5],
            [value],
            marker=markers[j % len(markers)],
            s=60,
            zorder=3,
            color=PALETTE[(len(curves) + j) % len(PALETTE)],
            label=name,
        )
    ax.set_xlabel("fraction of weights set to zero")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    return fig


def observer_ranges(
    values: torch.Tensor, ranges: Mapping[str, tuple[float, float]], bins: int = 80
) -> Figure:
    """A histogram of the observed values with each observer's representable range.

    The log-scaled count axis keeps the few outliers visible next to the bulk.
    """
    fig = new_figure(6.4, 3.4)
    ax = fig.subplots()
    ax.hist(to_numpy(values), bins=bins, color=PALETTE[7], alpha=0.6)
    ax.set_yscale("log")
    styles = ("-", "--", ":", "-.")
    for i, (name, (_low, high)) in enumerate(ranges.items()):
        ax.axvline(
            high,
            color=PALETTE[i],
            linestyle=styles[i % 4],
            linewidth=1.5,
            label=f"{name}: up to {high:.3g}",
        )
    ax.set_xlabel("activation value")
    ax.set_ylabel("count (log)")
    ax.legend(frameon=False, fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def number_lines(
    values: Mapping[str, torch.Tensor], marks: Mapping[str, float] | None = None
) -> Figure:
    """Every positive representable value of a few formats on a log axis.

    Dense ticks mean fine precision; where a row ends is the format's range.
    """
    fig = new_figure(6.6, 0.8 + 0.6 * len(values))
    ax = fig.subplots()
    for i, v in enumerate(values.values()):
        positive = v[(v > 0) & v.isfinite()]
        ax.scatter(
            to_numpy(positive),
            [i] * len(positive),
            marker="|",
            s=120,
            color=PALETTE[i % len(PALETTE)],
        )
    for name, x in (marks or {}).items():
        ax.axvline(x, color=PALETTE[7], linestyle=":", linewidth=1)
        ax.text(x, len(values) - 0.45, name, fontsize=7, rotation=90, va="top", ha="right")
    ax.set_xscale("log")
    ax.set_yticks(range(len(values)), list(values), fontsize=8)
    ax.set_ylim(-0.6, len(values) - 0.4)
    ax.set_xlabel("positive representable values (log scale)")
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def per_row_lines(
    x: Sequence[float],
    series: Mapping[str, Sequence[float]],
    xlabel: str,
    ylabel: str,
    logx: bool = True,
) -> Figure:
    """A few series over a shared x axis, with markers (one point per row of a tensor)."""
    fig = new_figure(6.0, 3.4)
    ax = fig.subplots()
    for i, (name, ys) in enumerate(series.items()):
        ax.plot(list(x), list(ys), marker="o", color=PALETTE[i], label=name)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def memory_timeline(
    tensors: Sequence[Mapping[str, Any]], arena: int | None = None, title: str = ""
) -> Figure:
    """Planned tensors as boxes: x is the instruction range a tensor is alive, y its bytes.

    Two boxes may share rows of the arena only if they never overlap in time,
    which is exactly what a memory planner has to guarantee.
    """
    from matplotlib.patches import Rectangle

    fig = new_figure(6.8, 3.8)
    ax = fig.subplots()
    top = 0
    for i, t in enumerate(tensors):
        start, end = t["first use"], t["last use"]
        color = PALETTE[i % len(PALETTE)]
        ax.add_patch(
            Rectangle(
                (start, t["offset"]),
                max(end - start, 0.6),
                t["bytes"],
                facecolor=color,
                edgecolor="#333333",
                alpha=0.75,
                linewidth=0.6,
            )
        )
        if t["bytes"] >= (arena or 1) * 0.04:
            ax.text(
                start + 0.2, t["offset"] + t["bytes"] / 2, t["tensor"], fontsize=6.5, va="center"
            )
        top = max(top, t["offset"] + t["bytes"])
        ax.set_xlim(right=max(ax.get_xlim()[1], end + 1))
    limit = max(arena or 0, top)
    ax.set_ylim(0, limit * 1.05)
    if arena:
        ax.axhline(arena, color=PALETTE[3], linestyle="--", linewidth=1)
        ax.text(
            ax.get_xlim()[1],
            arena,
            f" arena {arena} B",
            color=PALETTE[3],
            fontsize=7,
            va="bottom",
            ha="right",
        )
    ax.set_xlim(left=min((t["first use"] for t in tensors), default=0) - 0.5)
    ax.set_xlabel("instruction (lifetime)")
    ax.set_ylabel("offset in the arena (bytes)")
    ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def delegation_mermaid(
    rows: Sequence[Mapping[str, Any]], delegates: Mapping[str, Mapping[str, Any]]
) -> str:
    """A lowered graph as mermaid text, each delegate drawn as a box of its original ops.

    `rows` are the nodes of the lowered graph (name, op, target, inputs);
    `delegates` maps a lowered module's name to its backend_id and the list
    of operators it replaced. Portable operators stay plain boxes.
    """

    def label(text: Any) -> str:
        return str(text).replace('"', "'").replace("<", "‹").replace(">", "›")

    by_name = {row["name"]: row for row in rows}
    alias: dict[str, str] = {}
    for row in rows:
        target = str(row.get("target", ""))
        if "executorch_call_delegate" in target:
            module = next((i for i in row["inputs"] if i in delegates), None)
            if module:
                alias[row["name"]] = f"D_{module}"
        elif target.endswith("getitem") and row["inputs"]:
            alias[row["name"]] = alias.get(row["inputs"][0], row["inputs"][0])
    lines = ["flowchart LR"]
    ids = {}
    for i, row in enumerate(rows):
        name = row["name"]
        if name in alias or name in delegates or row["op"] == "get_attr":
            continue
        ids[name] = f"n{i}"
        text = name if row["op"] in ("placeholder", "output") else str(row.get("target", name))
        shape = ('(["', '"])') if row["op"] in ("placeholder", "output") else ('["', '"]')
        lines.append(f"    n{i}{shape[0]}{label(text)}{shape[1]}")
    for module, info in delegates.items():
        lines.append(f'    subgraph D_{module}["{label(info["backend_id"])} · {module}"]')
        ops = info.get("original operators", [])
        for j, op in enumerate(ops):
            lines.append(f'        D_{module}_{j}["{label(op)}"]')
        for j in range(len(ops) - 1):
            lines.append(f"        D_{module}_{j} --> D_{module}_{j + 1}")
        lines.append("    end")
        lines.append(f"    style D_{module} fill:{PALETTE[1]}33,stroke:{PALETTE[1]}")
    edges = set()
    for row in rows:
        target_id = ids.get(row["name"]) or (
            alias.get(row["name"]) if "executorch_call_delegate" in str(row.get("target")) else None
        )
        if target_id is None:
            continue
        for source in row["inputs"]:
            if source in delegates or by_name.get(source, {}).get("op") == "get_attr":
                continue
            source_id = ids.get(source) or alias.get(source)
            if source_id and source_id != target_id and (source_id, target_id) not in edges:
                edges.add((source_id, target_id))
                lines.append(f"    {source_id} --> {target_id}")
    return "\n".join(lines)


def event_timeline(events: Sequence[Mapping[str, Any]], time_unit_ns: float = 1.0) -> Figure:
    """Profiled events as a Gantt chart: one row per event, one bar per run.

    `events` hold `event`, `run`, `start` (raw timestamp) and `ms` (duration).
    Each run is shifted so that its first event starts at zero, so the runs
    overlay and their variation is visible.
    """
    names = list(dict.fromkeys(e["event"] for e in events))
    runs = sorted({e["run"] for e in events})
    first = {r: min(e["start"] for e in events if e["run"] == r) for r in runs}
    fig = new_figure(6.8, 0.9 + 0.38 * len(names))
    ax = fig.subplots()
    height = 0.8 / max(len(runs), 1)
    for e in events:
        row = names.index(e["event"])
        offset = (e["start"] - first[e["run"]]) * time_unit_ns / 1e6
        y = row + (runs.index(e["run"]) - (len(runs) - 1) / 2) * height
        ax.barh(
            y,
            e["ms"],
            left=offset,
            height=height * 0.9,
            color=PALETTE[runs.index(e["run"]) % len(PALETTE)],
        )
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("ms since the start of the run (one color per run)")
    ax.spines[["top", "right"]].set_visible(False)
    return fig
