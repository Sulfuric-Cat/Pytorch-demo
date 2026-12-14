"""Figures for core/43 to core/47: collectives, DDP, DTensor, pipelining, RPC.

Same rules as `viz.common`: take plain data, return a matplotlib `Figure` (from
`new_figure`) or diagram text, never import marimo, never use pyplot state.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle

from torch_tour.viz.common import PALETTE, new_figure, to_numpy

__all__ = ["rank_tensors", "sampler_shards", "schedule_timeline"]


def _label(value: float) -> str:
    return f"{value:.0f}" if float(value).is_integer() else f"{value:.2f}"


def rank_tensors(
    panels: Mapping[str, Sequence[torch.Tensor | None]], title: str = "", cell: float = 0.5
) -> Figure:
    """What every rank holds, panel by panel (for example "before" and "after").

    Each panel maps to one 1-D tensor per rank; `None` means the rank holds
    nothing there. Rows are ranks. All panels share one color scale, so a value
    that travelled from one rank to another keeps its color and can be followed
    by eye; the number is written in every cell because color alone is not exact.
    """
    names = list(panels)
    ranks = max(len(rows) for rows in panels.values())
    present = [t.detach().flatten() for rows in panels.values() for t in rows if t is not None]
    values = torch.cat([t.to(torch.float64) for t in present]) if present else torch.zeros(1)
    low, high = float(values.min()), float(values.max())
    span = (high - low) or 1.0
    widths = [max([1] + [t.numel() for t in panels[name] if t is not None]) for name in names]
    fig = new_figure(1.0 + cell * sum(widths) + 0.5 * len(names), 0.9 + 0.48 * ranks)
    axes = fig.subplots(1, len(names), squeeze=False, width_ratios=widths)[0]
    cmap = colormaps["viridis"]
    for ax, name, width in zip(axes, names, widths, strict=True):
        rows = list(panels[name]) + [None] * (ranks - len(panels[name]))
        for r, tensor in enumerate(rows):
            if tensor is None:
                ax.text(width / 2, r + 0.5, "—", ha="center", va="center", color="#999999")
                continue
            data = to_numpy(tensor.detach().flatten())
            for c, value in enumerate(data):
                shade = (float(value) - low) / span
                ax.add_patch(
                    Rectangle((c, r), 1, 1, facecolor=cmap(shade), edgecolor="white", linewidth=1)
                )
                ax.text(
                    c + 0.5,
                    r + 0.5,
                    _label(value),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if shade < 0.6 else "black",
                )
        ax.set_xlim(0, width)
        ax.set_ylim(ranks, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(name, fontsize=10)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].set_yticks([r + 0.5 for r in range(ranks)], [f"rank {r}" for r in range(ranks)])
    axes[0].tick_params(length=0, labelsize=9)
    if title:
        fig.suptitle(title, fontsize=10)
    return fig


def sampler_shards(
    epochs: Sequence[Sequence[Sequence[int]]], dataset_size: int, title: str = ""
) -> Figure:
    """Which rank draws which dataset index, epoch by epoch.

    `epochs[e][r]` is the list of indices rank `r` sees in epoch `e`, in order.
    One block of rows per epoch, one row per rank, one cell per position in that
    rank's epoch; the cell shows the dataset index and is colored by rank.
    Indices a sampler repeats to make all shards equally long get a dark outline.
    """
    ranks = len(epochs[0])
    length = max(len(shard) for epoch in epochs for shard in epoch)
    rows = len(epochs) * (ranks + 1) - 1
    fig = new_figure(max(5.2, min(1.6 + 0.42 * length, 11.0)), 0.7 + 0.34 * rows)
    ax = fig.subplots()
    ticks, labels = [], []
    for e, epoch in enumerate(epochs):
        seen: set[int] = set()
        counts: dict[int, int] = {}
        for shard in epoch:
            for index in shard:
                counts[index] = counts.get(index, 0) + 1
        for r, shard in enumerate(epoch):
            y = e * (ranks + 1) + r
            ticks.append(y + 0.5)
            labels.append(f"epoch {e} · rank {r}")
            for position, index in enumerate(shard):
                repeated = counts[index] > 1 and index in seen
                seen.add(index)
                ax.add_patch(
                    Rectangle(
                        (position, y),
                        1,
                        1,
                        facecolor=PALETTE[r % len(PALETTE)],
                        alpha=0.55,
                        edgecolor="black" if repeated else "white",
                        linewidth=1.6 if repeated else 1.0,
                    )
                )
                ax.text(position + 0.5, y + 0.5, str(index), ha="center", va="center", fontsize=8)
    ax.set_xlim(0, length)
    ax.set_ylim(rows, 0)
    ax.set_yticks(ticks, labels, fontsize=8)
    ax.set_xticks([])
    ax.set_xlabel(f"position in the rank's epoch · dataset of {dataset_size} items", fontsize=9)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def schedule_timeline(
    actions: Mapping[int, Sequence[tuple[str, int] | None]], title: str = ""
) -> Figure:
    """A pipeline schedule: what each rank does in each time slot.

    `actions[rank]` is that rank's list of slots; a slot is `("F", microbatch)`
    for a forward, `("B", microbatch)` for a backward, or `None` when the rank
    waits. Forward and backward differ in color and in letter, and the number is
    the microbatch, so the diagonal bands of one microbatch moving through the
    stages are easy to follow.
    """
    colors = {"F": PALETTE[0], "B": PALETTE[1]}
    names = {"F": "forward", "B": "backward"}
    ranks = sorted(actions)
    slots = max(len(actions[r]) for r in ranks)
    fig = new_figure(min(1.6 + 0.5 * slots, 11.0), 1.1 + 0.5 * len(ranks))
    ax = fig.subplots()
    kinds: list[str] = []
    for row, rank in enumerate(ranks):
        for slot, action in enumerate(actions[rank]):
            if action is None:
                continue
            kind, microbatch = action
            if kind not in colors:
                colors[kind] = PALETTE[(len(colors)) % len(PALETTE)]
                names[kind] = kind
            if kind not in kinds:
                kinds.append(kind)
            ax.add_patch(
                Rectangle((slot, row), 1, 1, facecolor=colors[kind], alpha=0.6, edgecolor="white")
            )
            ax.text(
                slot + 0.5, row + 0.5, f"{kind}{microbatch}", ha="center", va="center", fontsize=8
            )
    ax.set_xlim(0, slots)
    ax.set_ylim(len(ranks), 0)
    ax.set_yticks([i + 0.5 for i in range(len(ranks))], [f"stage {r}" for r in ranks])
    ax.set_xticks([i + 0.5 for i in range(slots)], [str(i) for i in range(slots)], fontsize=7)
    ax.set_xlabel("time slot")
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.legend(
        handles=[Patch(facecolor=colors[k], alpha=0.6, label=names[k]) for k in kinds],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.45 / (0.5 * len(ranks) + 0.4)),
        ncols=len(kinds) or 1,
        frameon=False,
        fontsize=8,
    )
    if title:
        ax.set_title(title, fontsize=10)
    return fig
