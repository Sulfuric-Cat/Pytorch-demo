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

__all__ = [
    "device_mesh_grid",
    "fsdp_shards",
    "owner_grids",
    "pipeline_timeline",
    "placement_grids",
    "rank_tensors",
    "rpc_sequence",
    "sampler_shards",
    "schedule_timeline",
]

# Codes for cells that no single rank owns, used by `owner_grids`.
EVERY_RANK = -1
PARTIAL_SUM = -2
_SPECIAL = {
    EVERY_RANK: ("#BBBBBB", "every rank (replicated)"),
    PARTIAL_SUM: ("#F3E3B3", "every rank holds a summand (partial)"),
}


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


def owner_grids(
    panels: Mapping[str, torch.Tensor],
    values: Mapping[str, Sequence[Sequence[str]]] | None = None,
    title: str = "",
    cell: float = 0.42,
    legend_names: Mapping[int, str] | None = None,
    min_width: int = 1,
) -> Figure:
    """Grids of cells colored by the rank that holds them, one panel per layout.

    `panels[name]` is a 2-D integer tensor: a rank number, `EVERY_RANK` or
    `PARTIAL_SUM`. `values[name]`, if given, is the text for every cell. The
    legend lists only the codes that occur; `legend_names` renames them (for
    example "dp group 0" instead of "rank 0" when the codes are groups).
    `min_width` reserves room (in cells) for the title of narrow panels.
    """
    names = list(panels)
    grids = [torch.as_tensor(panels[name]).reshape(len(panels[name]), -1) for name in names]
    rows = max(g.shape[0] for g in grids)
    widths = [max(g.shape[1], min_width) for g in grids]
    fig = new_figure(
        max(4.0, min(1.0 + cell * sum(widths) + 0.6 * len(names), 12.0)), 1.3 + cell * rows
    )
    axes = fig.subplots(1, len(names), squeeze=False, width_ratios=widths)[0]
    used: set[int] = set()
    for ax, name, grid in zip(axes, names, grids, strict=True):
        texts = values.get(name) if values else None
        for r in range(grid.shape[0]):
            for c in range(grid.shape[1]):
                code = int(grid[r, c])
                used.add(code)
                color = _SPECIAL[code][0] if code in _SPECIAL else PALETTE[code % len(PALETTE)]
                ax.add_patch(
                    Rectangle((c, r), 1, 1, facecolor=color, alpha=0.75, edgecolor="white")
                )
                if texts is not None:
                    ax.text(c + 0.5, r + 0.5, texts[r][c], ha="center", va="center", fontsize=8)
        ax.set_xlim(0, grid.shape[1])
        ax.set_ylim(rows, 0)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(name, fontsize=9)
        for side in ax.spines.values():
            side.set_visible(False)
    labels = dict(legend_names or {})
    handles = []
    for code in sorted(used, key=lambda c: (c < 0, c)):
        color, label = _SPECIAL.get(code, (PALETTE[code % len(PALETTE)], f"rank {code}"))
        handles.append(Patch(facecolor=color, alpha=0.75, label=labels.get(code, label)))
    fig.legend(handles=handles, loc="outside lower center", ncols=min(len(handles), 4), fontsize=8)
    if title:
        fig.suptitle(title, fontsize=10)
    return fig


def placement_grids(
    owners: Mapping[str, torch.Tensor], values: torch.Tensor, title: str = ""
) -> Figure:
    """Where each element of one logical matrix lives under several placements.

    Each panel is the full logical matrix; the color says which rank stores the
    element and the number is the element itself, so a Shard reads as blocks of
    color and a Replicate as one gray block.
    """
    text = [[_label(float(v)) for v in row] for row in values.tolist()]
    return owner_grids(owners, {name: text for name in owners}, title=title)


def device_mesh_grid(mesh: Sequence[Sequence[int]], dim_names: Sequence[str]) -> Figure:
    """A 2-D device mesh drawn twice: once colored by the groups along the last
    dimension (rows), once by the groups along the first (columns)."""
    grid = torch.tensor(mesh)
    rows, cols = grid.shape
    text = [[f"rank {rank}" for rank in row] for row in grid.tolist()]
    by_row = torch.arange(rows).unsqueeze(1).expand(rows, cols)
    by_col = torch.arange(cols).unsqueeze(0).expand(rows, cols)
    first, last = dim_names
    panels = {
        f"one '{last}' group per row": by_row,
        f"one '{first}' group per column": by_col + rows,
    }
    names = {i: f"'{last}' group {i}" for i in range(rows)}
    names.update({rows + j: f"'{first}' group {j}" for j in range(cols)})
    return owner_grids(panels, {name: text for name in panels}, cell=1.1, legend_names=names)


def fsdp_shards(shards: Sequence[Mapping[str, object]], world_size: int, title: str = "") -> Figure:
    """Which rank holds which rows of every parameter under FSDP2.

    `shards` has one row per parameter with "parameter", "global shape" and
    "rank r shape" entries. FSDP2 shards dim 0 like `torch.chunk`, so each
    rank's rows follow the previous rank's.
    """
    panels: dict[str, torch.Tensor] = {}
    for row in shards:
        shape = tuple(row["global shape"])  # type: ignore[arg-type]
        owner = torch.full((shape[0], shape[1] if len(shape) > 1 else 1), EVERY_RANK)
        start = 0
        for rank in range(world_size):
            size = int(row[f"rank {rank} shape"][0])  # type: ignore[index]
            owner[start : start + size] = rank
            start += size
        panels[f"{row['parameter']}\n{shape}"] = owner
    return owner_grids(panels, title=title, cell=0.2, min_width=5)


def pipeline_timeline(
    actions: Mapping[int, Sequence[Mapping[str, int | str] | None]], title: str = ""
) -> Figure:
    """A pipeline schedule with several stages per rank.

    `actions[rank]` is the rank's list of time slots; each slot is `None` (idle)
    or a dict with "kind" ("F" forward, "B" full backward, "I" backward for the
    input, "W" backward for the weights), "stage" and "microbatch". Color shows
    the kind, the label `F3` the microbatch, and the small `s2` the stage; the
    later half of the stages is drawn darker, so an interleaved schedule shows
    which of a rank's stages is working.
    """
    colors = {"F": PALETTE[0], "B": PALETTE[1], "I": PALETTE[3], "W": PALETTE[2]}
    names = {"F": "forward", "B": "backward", "I": "backward (input)", "W": "backward (weights)"}
    ranks = sorted(actions)
    slots = max(len(actions[r]) for r in ranks)
    stages = 1 + max(int(a["stage"]) for r in ranks for a in actions[r] if a is not None)
    width = min(1.8 + 0.42 * slots, 13.0)
    fig = new_figure(width, 1.2 + 0.55 * len(ranks))
    ax = fig.subplots()
    kinds: list[str] = []
    for row, rank in enumerate(ranks):
        for slot, action in enumerate(actions[rank]):
            if action is None:
                continue
            kind = str(action["kind"])
            if kind not in kinds:
                kinds.append(kind)
            ax.add_patch(
                Rectangle(
                    (slot, row),
                    1,
                    1,
                    facecolor=colors.get(kind, PALETTE[4]),
                    alpha=0.85 if 2 * int(action["stage"]) >= stages else 0.4,
                    edgecolor="white",
                )
            )
            ax.text(
                slot + 0.5,
                row + 0.42,
                f"{kind}{action['microbatch']}",
                ha="center",
                va="center",
                fontsize=8,
            )
            ax.text(
                slot + 0.5, row + 0.8, f"s{action['stage']}", ha="center", va="center", fontsize=6
            )
    ax.set_xlim(0, slots)
    ax.set_ylim(len(ranks), 0)
    ax.set_yticks([i + 0.5 for i in range(len(ranks))], [f"rank {r}" for r in ranks])
    step = max(1, slots // 20)
    ax.set_xticks([i + 0.5 for i in range(0, slots, step)], [str(i) for i in range(0, slots, step)])
    ax.tick_params(length=0, labelsize=8)
    ax.set_xlabel("time slot (an action waits for the actions it depends on)", fontsize=8)
    for side in ax.spines.values():
        side.set_visible(False)
    handles = [
        Patch(facecolor=colors.get(k, PALETTE[4]), alpha=0.6, label=names.get(k, k))
        for k in sorted(kinds, key=lambda k: "FBIW".find(k) % 5)
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles) or 1, fontsize=8)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def rpc_sequence(events: Sequence[Mapping[str, str]]) -> str:
    """Mermaid sequence-diagram text for a list of RPC messages.

    Each event has "from", "to" and "label"; an optional "reply" (truthy) draws a
    dashed return arrow, and an event whose "from" equals its "to" becomes a
    note (something answered locally). Mermaid keeps the order of the list, so
    the diagram reads top to bottom in the order the calls were made.
    """
    lines = ["sequenceDiagram"]
    seen: list[str] = []
    for event in events:
        for who in (event["from"], event["to"]):
            if who not in seen:
                seen.append(who)
    lines += [f"    participant {who}" for who in seen]
    for event in events:
        label = str(event["label"]).replace(";", ",").replace("#", "")
        if event["from"] == event["to"]:
            lines.append(f"    Note over {event['from']}: {label}")
            continue
        arrow = "-->>" if event.get("reply") else "->>"
        lines.append(f"    {event['from']}{arrow}{event['to']}: {label}")
    return "\n".join(lines)
