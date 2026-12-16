"""Figures for the torchrec topics.

Same rules as `viz.common`: take plain data (tensors, numbers, lists), return a
matplotlib `Figure` (from `new_figure`) or diagram text. Never import marimo or the
ecosystem library itself here, so `torch_tour.viz` imports without the extras.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from torch_tour.viz.common import PALETTE, new_figure, to_numpy

__all__ = [
    "byte_layout",
    "dlrm_mermaid",
    "jagged_layout",
    "keyed_tensor_layout",
    "lr_schedules",
    "padding_cost",
    "row_assignment",
    "sharding_grid",
    "training_curves",
    "window_vs_lifetime",
]

_TEXT = "#333333"
_MUTED = "#999999"


def _box(ax, x: float, y: float, w: float, h: float, color: str, alpha: float = 0.55) -> None:
    ax.add_patch(
        Rectangle((x, y), w, h, facecolor=color, edgecolor="white", linewidth=2, alpha=alpha)
    )


def _frame(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


# ---------------------------------------------------------------------------
# torchrec/01
# ---------------------------------------------------------------------------


def jagged_layout(
    values: Sequence[int],
    lengths: Sequence[int],
    keys: Sequence[str] = ("feature",),
    title: str = "",
) -> Figure:
    """A (Keyed)JaggedTensor drawn twice: as stored and as the reader thinks of it.

    Top: the flat `values` buffer, one cell per id, colored by key, with the
    sample boundaries (offsets) marked under it. Bottom: the logical table of
    keys by samples, each cell listing its ids (an empty bag shows "∅").
    `lengths` is key-major, as in a KeyedJaggedTensor.
    """
    values = [int(v) for v in values]
    lengths = [int(n) for n in lengths]
    keys = list(keys)
    batch = len(lengths) // max(len(keys), 1)
    fig = new_figure(max(6.0, 0.48 * max(len(values), 1) + 1.6), 2.4 + 0.45 * len(keys))
    top, bottom = fig.subplots(2, 1, height_ratios=[1.0, 0.4 + 0.45 * len(keys)])

    # Flat buffer.
    position = 0
    offsets = [0]
    for index, length in enumerate(lengths):
        key = index // batch if batch else 0
        for _ in range(length):
            _box(top, position, 0, 1, 1, PALETTE[key % len(PALETTE)])
            top.text(position + 0.5, 0.5, str(values[position]), ha="center", va="center",
                     fontsize=8, color=_TEXT)  # fmt: skip
            position += 1
        offsets.append(position)
    for index, offset in enumerate(offsets):
        # A sample boundary: tick under the buffer, labelled with its offset.
        major = batch and index % batch == 0
        top.plot([offset, offset], [-0.15, 1.1], color=_TEXT if major else _MUTED,
                 linewidth=1.6 if major else 0.8)  # fmt: skip
    seen: dict[int, list[int]] = {}
    for offset in offsets:
        seen.setdefault(offset, []).append(offset)
    for offset in seen:
        top.text(offset, -0.45, str(offset), ha="center", va="center", fontsize=7, color=_MUTED)
    top.text(-0.3, -0.45, "offsets", ha="right", va="center", fontsize=7, color=_MUTED)
    top.text(-0.3, 0.5, "values", ha="right", va="center", fontsize=8, color=_TEXT)
    top.set_xlim(-2.2, max(position, 1) + 0.3)
    top.set_ylim(-0.8, 1.3)
    _frame(top)
    top.set_title(title or "as stored: one flat buffer", fontsize=10, loc="left")

    # Logical view.
    start = 0
    for k, key in enumerate(keys):
        row = len(keys) - 1 - k
        bottom.text(-0.1, row + 0.5, key, ha="right", va="center", fontsize=8, color=_TEXT)
        for i in range(batch):
            n = lengths[k * batch + i]
            ids = values[start : start + n]
            start += n
            color = PALETTE[k % len(PALETTE)]
            _box(bottom, i, row, 1, 1, color, alpha=0.25 if n else 0.08)
            label = ", ".join(map(str, ids)) if ids else "∅"
            bottom.text(i + 0.5, row + 0.5, label, ha="center", va="center", fontsize=7.5,
                        color=_TEXT if ids else _MUTED)  # fmt: skip
    for i in range(batch):
        bottom.text(i + 0.5, len(keys) + 0.25, f"sample {i}", ha="center", va="center",
                    fontsize=7.5, color=_MUTED)  # fmt: skip
    bottom.set_xlim(-1.4, max(batch, 1))
    bottom.set_ylim(0, len(keys) + 0.6)
    _frame(bottom)
    bottom.set_title("as read: keys × samples", fontsize=10, loc="left")
    return fig


def padding_cost(lengths: torch.Tensor, padded_bytes: int, jagged_bytes: int) -> Figure:
    """Histogram of bag lengths, and the bytes a padded vs a jagged layout needs."""
    data = to_numpy(lengths.flatten())
    fig = new_figure(8.0, 3.2)
    left, right = fig.subplots(1, 2, width_ratios=[2.2, 1])
    left.hist(data, bins=min(60, int(data.max()) + 1 if data.size else 1), color=PALETTE[0],
              edgecolor="white", linewidth=0.5)  # fmt: skip
    left.set_yscale("log")
    left.set_xlabel("ids per sample (bag length)")
    left.set_ylabel("samples (log scale)")
    left.axvline(float(data.max()) if data.size else 0, color=PALETTE[3], linewidth=1.5)
    left.text(float(data.max()) if data.size else 0, left.get_ylim()[1] * 0.6,
              " padded width", color=_TEXT, fontsize=8, ha="right")  # fmt: skip
    left.spines[["top", "right"]].set_visible(False)
    left.set_title("most bags are short; padding follows the longest", fontsize=10)

    names = ["padded", "jagged"]
    sizes = [padded_bytes / 1024, jagged_bytes / 1024]
    bars = right.bar(names, sizes, color=[PALETTE[3], PALETTE[2]], width=0.6)
    for bar, size in zip(bars, sizes, strict=True):
        right.text(bar.get_x() + bar.get_width() / 2, size, f"{size:.0f} KiB", ha="center",
                   va="bottom", fontsize=8, color=_TEXT)  # fmt: skip
    right.set_ylabel("KiB")
    right.spines[["top", "right"]].set_visible(False)
    right.set_title("memory of one feature", fontsize=10)
    return fig


def keyed_tensor_layout(
    values: torch.Tensor, keys: Sequence[str], length_per_key: Sequence[int], title: str = ""
) -> Figure:
    """A KeyedTensor's values as a grid, with one colored band per key over its columns."""
    data = to_numpy(values.detach().float())
    rows, cols = data.shape
    fig = new_figure(min(1.4 + 0.55 * cols, 10.0), 1.2 + 0.4 * rows)
    ax = fig.subplots()
    start = 0
    for k, (key, width) in enumerate(zip(keys, length_per_key, strict=True)):
        color = PALETTE[k % len(PALETTE)]
        for r in range(rows):
            for c in range(start, start + width):
                _box(ax, c, r, 1, 1, color, alpha=0.3)
                value = data[r, c]
                text = f"{value:.0f}" if float(value).is_integer() else f"{value:.2f}"
                ax.text(c + 0.5, r + 0.5, text, ha="center", va="center", fontsize=7.5,
                        color=_TEXT)  # fmt: skip
        ax.text(start + width / 2, -0.35, key, ha="center", va="center", fontsize=8.5,
                color=_TEXT, fontweight="bold")  # fmt: skip
        start += width
    ax.set_xlim(0, cols)
    ax.set_ylim(rows, -0.8)
    ax.set_yticks([r + 0.5 for r in range(rows)], [f"sample {r}" for r in range(rows)])
    ax.tick_params(length=0, labelsize=8)
    ax.set_xticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


# ---------------------------------------------------------------------------
# torchrec/02
# ---------------------------------------------------------------------------


def row_assignment(
    table: Sequence[Sequence[int]], hit_rate: Sequence[float], best: float | None = None
) -> Figure:
    """Which raw id owns each row of a managed-collision table, batch after batch.

    Left: one row of cells per batch (top to bottom), one column per table
    row. A cell is highlighted when its owner changed in that batch (an
    eviction), and -1 marks a row that is still free. Right: the share of each
    batch's ids that already had a row, against the best any fixed table of
    the same size could do.
    """
    steps, slots = len(table), len(table[0]) if table else 0
    fig = new_figure(10.0, 1.2 + 0.28 * steps)
    left, right = fig.subplots(1, 2, width_ratios=[2.4, 1])
    for t, row in enumerate(table):
        for r, owner in enumerate(row):
            changed = t > 0 and owner != table[t - 1][r]
            color = PALETTE[1] if changed else (PALETTE[0] if owner >= 0 else "#dddddd")
            _box(left, r, t, 1, 1, color, alpha=0.6 if changed else 0.25)
            left.text(r + 0.5, t + 0.5, "free" if owner < 0 else str(owner), ha="center",
                      va="center", fontsize=6.5, color=_TEXT if owner >= 0 else _MUTED)  # fmt: skip
    left.set_xlim(0, slots)
    left.set_ylim(steps, 0)
    left.set_xticks([r + 0.5 for r in range(slots)],
                    [f"row {r}" + (" (fallback)" if r == slots - 1 else "") for r in range(slots)],
                    fontsize=7, rotation=30, ha="right")  # fmt: skip
    left.set_yticks([t + 0.5 for t in range(steps)], [str(t) for t in range(steps)], fontsize=7)
    left.set_ylabel("batch")
    left.tick_params(length=0)
    for side in left.spines.values():
        side.set_visible(False)
    left.set_title("row owners (orange = new owner this batch)", fontsize=10, loc="left")

    right.plot(range(len(hit_rate)), list(hit_rate), color=PALETTE[0], linewidth=2,
               marker="o", markersize=3, label="ids that had a row")  # fmt: skip
    if best is not None:
        right.axhline(best, color=PALETTE[2], linewidth=1.5, linestyle="--",
                      label="best fixed table")  # fmt: skip
    right.set_ylim(0, 1)
    right.set_xlabel("batch")
    right.set_ylabel("hit rate")
    right.grid(alpha=0.25)
    right.spines[["top", "right"]].set_visible(False)
    right.legend(frameon=False, fontsize=8, loc="lower right")
    return fig


# ---------------------------------------------------------------------------
# torchrec/03
# ---------------------------------------------------------------------------


def dlrm_mermaid(
    stages: Mapping[str, Sequence[int]],
    types: Mapping[str, str],
    parameters: Mapping[str, int] | None = None,
) -> str:
    """The four arches of a torchrec reference model as a mermaid flowchart.

    Each box names the arch class, its output shape and parameter count, so
    the diagram reads as "what goes in, what comes out, what is learned".
    """
    parameters = parameters or {}

    def label(name: str) -> str:
        shape = " x ".join(str(s) for s in stages.get(name, ()))
        count = f"<br/>{parameters[name]} params" if name in parameters else ""
        return f'"{name}: {types.get(name, "")}<br/>out ({shape}){count}"'

    return "\n".join(
        [
            "flowchart LR",
            '    D(["dense features"]) --> DA[' + label("dense_arch") + "]",
            '    S(["sparse KJT"]) --> SA[' + label("sparse_arch") + "]",
            "    DA --> IA[" + label("inter_arch") + "]",
            "    SA --> IA",
            "    IA --> OA[" + label("over_arch") + "]",
            '    OA --> Y(["click score"])',
        ]
    )


def lr_schedules(curves: Mapping[str, Sequence[float]], warmup_iters: int, total_iters: int):
    """Learning rate per step for several WarmupPolicy settings, stage limits marked."""
    fig = new_figure(8.0, 3.6)
    ax = fig.subplots()
    for i, (name, rates) in enumerate(curves.items()):
        ax.plot(range(len(rates)), list(rates), color=PALETTE[i % len(PALETTE)], linewidth=1.8,
                label=name.lower())  # fmt: skip
    for x, text in ((warmup_iters, "end of warm-up"), (total_iters, "end of stage 2")):
        ax.axvline(x, color=_MUTED, linewidth=1, linestyle=":")
        ax.text(x, ax.get_ylim()[1], f" {text}", fontsize=7.5, color=_MUTED, va="top")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("learning rate")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    return fig


def training_curves(
    loss: Sequence[float], auc: Sequence[float], oracle: float | None = None, title: str = ""
) -> Figure:
    """Training loss and held-out AUC side by side (two panels, never two y-axes)."""
    fig = new_figure(9.0, 3.2)
    left, right = fig.subplots(1, 2)
    steps = range(1, len(loss) + 1)
    left.plot(steps, list(loss), color=PALETTE[0], linewidth=1.2)
    left.set_xlabel("step")
    left.set_ylabel("training loss (BCE)")
    left.set_title("loss per batch", fontsize=10)
    right.plot(steps, list(auc), color=PALETTE[2], linewidth=1.8, label="model")
    if oracle is not None:
        right.axhline(oracle, color=PALETTE[3], linewidth=1.5, linestyle="--",
                      label="true probabilities")  # fmt: skip
    right.axhline(0.5, color=_MUTED, linewidth=1, linestyle=":")
    right.set_ylim(0.4, 1.0)
    right.set_xlabel("step")
    right.set_ylabel("AUC (held-out)")
    right.set_title("held-out AUC", fontsize=10)
    right.legend(frameon=False, fontsize=8, loc="lower right")
    for ax in (left, right):
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    if title:
        fig.suptitle(title, fontsize=10)
    return fig


# ---------------------------------------------------------------------------
# torchrec/04
# ---------------------------------------------------------------------------


def window_vs_lifetime(
    series: Mapping[str, Sequence[float]],
    metrics: Sequence[str] = ("ne", "calibration", "ctr", "auc"),
    event: int | None = None,
    columns: int = 2,
) -> Figure:
    """Small multiples, one per metric: the window value and the lifetime value per batch.

    Same colors in every panel (window blue, lifetime orange), so the legend
    is needed only once; `event` marks the batch where the data changed.
    """
    rows = -(-len(metrics) // columns)
    fig = new_figure(4.2 * columns, 2.4 * rows)
    axes = fig.subplots(rows, columns, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, name in zip(axes.flat, metrics, strict=False):
        ax.axis("on")
        for color, scope in ((PALETTE[0], "window"), (PALETTE[1], "lifetime")):
            values = series.get(f"{scope}_{name}")
            if values:
                ax.plot(range(1, len(values) + 1), list(values), color=color, linewidth=1.8,
                        label=scope)  # fmt: skip
        if event is not None:
            ax.axvline(event + 0.5, color=_MUTED, linewidth=1, linestyle=":")
        ax.set_title(name, fontsize=10, loc="left")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    axes.flat[0].legend(frameon=False, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("batch", fontsize=8)
    return fig


# ---------------------------------------------------------------------------
# torchrec/05
# ---------------------------------------------------------------------------


def sharding_grid(
    shards: Sequence[Mapping[str, object]],
    world_size: int,
    memory: Sequence[float] | None = None,
    memory_label: str = "MiB",
) -> Figure:
    """Which part of which table lives on which rank, plus memory per rank.

    Left: one row per table, one column per rank. Inside each cell a box
    shows the slice of the table that rank holds (its width is the share of
    columns, its height the share of rows), colored by sharding type. Right:
    the estimated memory each rank ends up with.
    """
    tables = list(dict.fromkeys(str(s["table"]) for s in shards))
    types = list(dict.fromkeys(str(s["sharding type"]) for s in shards))
    full: dict[str, tuple[int, int]] = {}
    for s in shards:
        r0, c0 = s["shard_offsets"]  # type: ignore[misc]
        nr, nc = s["shard_sizes"]  # type: ignore[misc]
        rows, cols = full.get(str(s["table"]), (0, 0))
        full[str(s["table"])] = (max(rows, r0 + nr), max(cols, c0 + nc))
    fig = new_figure(9.5 if memory is not None else 7.0, 1.4 + 0.55 * len(tables))
    if memory is not None:
        left, right = fig.subplots(1, 2, width_ratios=[2.2, 1])
    else:
        left, right = fig.subplots(), None
    for t in range(len(tables)):
        for r in range(world_size):
            left.add_patch(Rectangle((r + 0.05, t + 0.05), 0.9, 0.9, facecolor="#f4f4f4",
                                     edgecolor="white"))  # fmt: skip
    for s in shards:
        t, r = tables.index(str(s["table"])), int(s["rank"])  # type: ignore[arg-type]
        rows, cols = full[str(s["table"])]
        r0, c0 = s["shard_offsets"]  # type: ignore[misc]
        nr, nc = s["shard_sizes"]  # type: ignore[misc]
        color = PALETTE[types.index(str(s["sharding type"])) % len(PALETTE)]
        x = r + 0.05 + 0.9 * c0 / cols
        y = t + 0.05 + 0.9 * r0 / rows
        left.add_patch(Rectangle((x, y), 0.9 * nc / cols, 0.9 * nr / rows, facecolor=color,
                                 edgecolor="white", linewidth=1.5, alpha=0.75))  # fmt: skip
    left.set_xlim(0, world_size)
    left.set_ylim(len(tables), 0)
    left.set_xticks([r + 0.5 for r in range(world_size)], [f"rank {r}" for r in range(world_size)],
                    fontsize=8)  # fmt: skip
    left.set_yticks([t + 0.5 for t in range(len(tables))],
                    [f"{t} ({full[t][0]:,} x {full[t][1]})" for t in tables], fontsize=8)  # fmt: skip
    left.tick_params(length=0)
    for side in left.spines.values():
        side.set_visible(False)
    handles = [Rectangle((0, 0), 1, 1, facecolor=PALETTE[i % len(PALETTE)], alpha=0.75)
               for i in range(len(types))]  # fmt: skip
    left.legend(handles, types, frameon=False, fontsize=8, loc="upper center",
                bbox_to_anchor=(0.5, -0.04 - 0.3 / max(len(tables), 1)), ncol=len(types))  # fmt: skip
    left.set_title("table slices per rank (box = rows x columns held)", fontsize=10, loc="left")
    if right is not None and memory is not None:
        right.barh([f"rank {r}" for r in range(len(memory))], list(memory), color=PALETTE[0])
        right.invert_yaxis()
        right.set_xlabel(memory_label)
        right.spines[["top", "right"]].set_visible(False)
        right.set_title("estimated memory", fontsize=10)
    return fig


def byte_layout(segments: Mapping[str, int], title: str = "") -> Figure:
    """One stored row as a strip of byte segments (for example scale, bias, codes, padding)."""
    total = sum(segments.values())
    fig = new_figure(8.0, 1.5)
    ax = fig.subplots()
    start, small = 0, []
    for i, (name, size) in enumerate(segments.items()):
        color = PALETTE[i % len(PALETTE)] if name != "padding" else "#dddddd"
        _box(ax, start, 0, size, 1, color, alpha=0.7)
        # Narrow segments get a number inside and their name in the caption.
        label = f"{name}\n{size} B" if size >= total * 0.08 else str(len(small) + 1)
        if size < total * 0.08:
            small.append(f"{len(small) + 1} = {name} ({size} B)")
        ax.text(start + size / 2, 0.5, label, ha="center", va="center", fontsize=8, color=_TEXT)
        start += size
    ax.set_xlim(0, total)
    ax.set_ylim(0, 1)
    if small:
        ax.set_xlabel(",  ".join(small), fontsize=8, color=_TEXT)
    ax.set_yticks([])
    ax.set_xticks([0, total], ["byte 0", f"byte {total}"], fontsize=8)
    for side in ax.spines.values():
        side.set_visible(False)
    if title:
        ax.set_title(title, fontsize=10, loc="left")
    return fig
