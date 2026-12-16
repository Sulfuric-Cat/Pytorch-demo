"""Figures for the TorchRL topics.

Same rules as `viz.common`: take plain data (tensors, numbers, lists), return a
matplotlib `Figure` (from `new_figure`) or diagram text. Never import marimo or the
ecosystem library itself here, so `torch_tour.viz` imports without the extras.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from matplotlib.figure import Figure

from torch_tour.viz.common import PALETTE, new_figure, to_numpy

__all__ = [
    "advantage_panels",
    "bar_groups",
    "grid_values",
    "grid_world",
    "histograms",
    "layout_mermaid",
    "paths_2d",
    "priority_figure",
    "series_panels",
    "storage_strip",
    "tictactoe_boards",
    "transform_pipeline_mermaid",
]


def _as_list(values: Sequence[float] | torch.Tensor) -> list[float]:
    if isinstance(values, torch.Tensor):
        return to_numpy(values.flatten()).tolist()
    return [float(v) for v in values]


def series_panels(
    panels: Mapping[str, Mapping[str, Sequence[float] | torch.Tensor]],
    xlabel: str = "step",
    columns: int = 1,
    panel_height: float = 1.6,
    width: float = 7.0,
    markers: Sequence[int] = (),
    log: Sequence[str] = (),
    title: str = "",
) -> Figure:
    """Several small line plots sharing an x axis, one panel per entry.

    `panels` maps a panel title to {series name: values}. `markers` draws dashed
    vertical lines (episode ends, resets) on every panel so events line up.
    """
    names = list(panels)
    rows = -(-len(names) // columns)
    fig = new_figure(width, panel_height * rows + (0.4 if title else 0.2))
    axes = fig.subplots(rows, columns, squeeze=False, sharex=True)
    for ax in axes.flat[len(names) :]:
        ax.axis("off")
    for ax, name in zip(axes.flat, names, strict=False):
        for i, (label, values) in enumerate(panels[name].items()):
            ys = _as_list(values)
            ax.plot(range(len(ys)), ys, color=PALETTE[i % len(PALETTE)], lw=1.5, label=label)
        for x in markers:
            ax.axvline(x, color="#999999", lw=0.8, ls="--")
        if name in log:
            ax.set_yscale("symlog", linthresh=1e-3)
        ax.set_title(name, fontsize=9, loc="left")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        if len(panels[name]) > 1:
            ax.legend(frameon=False, fontsize=7, loc="best")
    for ax in axes[-1]:
        ax.set_xlabel(xlabel, fontsize=8)
    if title:
        fig.suptitle(title, fontsize=10)
    return fig


def grid_world(
    visits: torch.Tensor,
    walls: torch.Tensor,
    title: str = "",
    path: Sequence[Sequence[int]] | None = None,
) -> Figure:
    """Visit counts of a grid world as a heatmap; walls dark, start S and goal G marked.

    A log color scale keeps rarely visited cells visible next to the start cell,
    which a random walk visits far more than any other.
    """
    from matplotlib.colors import LogNorm

    data = to_numpy(visits.float()).copy()
    size = data.shape[0]
    fig = new_figure(3.6, 3.4)
    ax = fig.subplots()
    masked = data.copy()
    masked[to_numpy(walls.float()) > 0] = float("nan")
    positive = masked[masked > 0]
    norm = (
        LogNorm(vmin=max(1.0, positive.min()), vmax=max(2.0, positive.max()))
        if positive.size
        else None
    )
    image = ax.imshow(masked + (masked == 0) * 1e-9, cmap="viridis", norm=norm)
    for r in range(size):
        for c in range(size):
            if walls[r, c]:
                ax.add_patch(_square(c, r, "#333333"))
            elif data[r, c] == 0:
                ax.add_patch(_square(c, r, "#f2f2f2"))
    ax.text(0, 0, "S", ha="center", va="center", color="white", fontsize=12, weight="bold")
    ax.text(
        size - 1,
        size - 1,
        "G",
        ha="center",
        va="center",
        color="#D55E00",
        fontsize=12,
        weight="bold",
    )
    if path:
        ys, xs = zip(*path, strict=True)
        ax.plot(xs, ys, color="#E69F00", lw=2.5, marker="o", ms=4)
    ax.set_xticks([])
    ax.set_yticks([])
    if norm is not None:
        fig.colorbar(image, ax=ax, shrink=0.8, label="visits (log scale)")
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def grid_values(
    values: torch.Tensor, walls: torch.Tensor, arrows: torch.Tensor | None = None, title: str = ""
) -> Figure:
    """A value per grid cell (for example max Q) with the greedy action drawn as an arrow."""
    data = to_numpy(values.float()).copy()
    size = data.shape[0]
    data[to_numpy(walls.float()) > 0] = float("nan")
    fig = new_figure(3.6, 3.4)
    ax = fig.subplots()
    image = ax.imshow(data, cmap="viridis")
    for r in range(size):
        for c in range(size):
            if walls[r, c]:
                ax.add_patch(_square(c, r, "#333333"))
            elif arrows is not None and not (r == size - 1 and c == size - 1):
                dy, dx = [(-1, 0), (0, 1), (1, 0), (0, -1)][int(arrows[r, c])]
                ax.annotate(
                    "",
                    xy=(c + 0.32 * dx, r + 0.32 * dy),
                    xytext=(c - 0.32 * dx, r - 0.32 * dy),
                    arrowprops={"arrowstyle": "->", "color": "white", "lw": 1.5},
                )
    ax.text(
        size - 1,
        size - 1,
        "G",
        ha="center",
        va="center",
        color="#D55E00",
        fontsize=12,
        weight="bold",
    )
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(image, ax=ax, shrink=0.8)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def _square(x: float, y: float, color: str):
    from matplotlib.patches import Rectangle

    return Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=color, edgecolor="white")


def paths_2d(
    paths: torch.Tensor,
    done: torch.Tensor | None = None,
    title: str = "",
    limit: float = 2.0,
    labels: Sequence[str] | None = None,
) -> Figure:
    """Trajectories in the plane, one color per env; episode ends start a new segment.

    `paths` is (envs, time, 2); `done` (envs, time) marks the last step of each
    episode, so the jump back to a fresh start position is not drawn as motion.
    """
    fig = new_figure(4.0, 3.8)
    ax = fig.subplots()
    p = to_numpy(paths)
    d = to_numpy(done.float()) if done is not None else None
    for env in range(p.shape[0]):
        color = PALETTE[env % len(PALETTE)]
        start = 0
        ends = [t for t in range(p.shape[1]) if d is not None and d[env, t] > 0] + [p.shape[1] - 1]
        for k, end in enumerate(ends):
            segment = p[env, start : end + 1]
            if len(segment):
                label = (labels[env] if labels else f"env {env}") if k == 0 else None
                ax.plot(segment[:, 0], segment[:, 1], color=color, lw=1.4, alpha=0.9, label=label)
                ax.plot(segment[0, 0], segment[0, 1], "o", color=color, ms=4)
            start = end + 1
    ax.plot(0, 0, marker="*", color="black", ms=12)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def tictactoe_boards(boards: Sequence[torch.Tensor], titles: Sequence[str] = ()) -> Figure:
    """Tic-tac-toe positions: 0 empty, 1 player 0 (X), 2 player 1 (O)."""
    n = len(boards)
    fig = new_figure(1.3 * n + 0.2, 1.6)
    axes = fig.subplots(1, n, squeeze=False)[0]
    for i, (ax, board) in enumerate(zip(axes, boards, strict=True)):
        for k in range(4):
            if 0 < k < 3:
                ax.axhline(k - 0.5, color="#555555", lw=1)
                ax.axvline(k - 0.5, color="#555555", lw=1)
        for r in range(3):
            for c in range(3):
                mark = {1: ("X", PALETTE[0]), 2: ("O", PALETTE[3])}.get(int(board[r, c]))
                if mark:
                    ax.text(
                        c,
                        r,
                        mark[0],
                        ha="center",
                        va="center",
                        fontsize=14,
                        color=mark[1],
                        weight="bold",
                    )
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(2.5, -0.5)
        ax.set_aspect("equal")
        ax.axis("off")
        if titles:
            ax.set_title(titles[i], fontsize=8)
    return fig


def layout_mermaid(root: Sequence[str], nested: Sequence[str], label: str = "next") -> str:
    """A transition TensorDict as a mermaid tree: root keys, and the keys under "next"."""
    lines = ["flowchart LR", '    td(["TensorDict"])']
    for i, key in enumerate(root):
        lines.append(f'    r{i}["{key}"]')
        lines.append(f"    td --> r{i}")
    lines.append(f'    nx(["{label}"])')
    lines.append("    td --> nx")
    for i, key in enumerate(nested):
        lines.append(f'    n{i}["{key}"]')
        lines.append(f"    nx --> n{i}")
    lines.append("    classDef next fill:#fde9d9,stroke:#D55E00")
    lines.append("    class nx," + ",".join(f"n{i}" for i in range(len(nested))) + " next")
    return "\n".join(lines)


def transform_pipeline_mermaid(stages: Sequence[tuple[str, Sequence[str]]]) -> str:
    """The base env followed by each transform, with the keys each one adds."""
    lines = ["flowchart LR"]
    for i, (name, added) in enumerate(stages):
        extra = "<br/>+ " + "<br/>+ ".join(added) if added else ""
        lines.append(f'    s{i}["<b>{name}</b>{extra}"]')
        if i:
            lines.append(f"    s{i - 1} --> s{i}")
    return "\n".join(lines)


def bar_groups(
    groups: Mapping[str, Mapping[str, float]],
    ylabel: str = "",
    title: str = "",
    logy: bool = False,
) -> Figure:
    """Grouped bars: {group: {series: value}}, one color per series."""
    names = list(groups)
    series = list(dict.fromkeys(s for g in groups.values() for s in g))
    fig = new_figure(max(4.0, 1.1 * len(names) + 1.5), 3.2)
    ax = fig.subplots()
    width = 0.8 / max(1, len(series))
    for i, s in enumerate(series):
        xs = [j + (i - (len(series) - 1) / 2) * width for j in range(len(names))]
        ax.bar(
            xs,
            [groups[g].get(s, 0.0) for g in names],
            width,
            label=s,
            color=PALETTE[i % len(PALETTE)],
        )
    ax.set_xticks(range(len(names)), names, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def storage_strip(
    rows: Mapping[str, torch.Tensor],
    title: str = "",
    cmap: str = "tab20",
    annotate: bool = True,
) -> Figure:
    """Integer tensors (storage slots, trajectory ids, sampled indices) as colored strips.

    Each row is one 1-D tensor drawn as a strip of cells; equal values share a
    color, so trajectories and sampled slices stand out as blocks.
    """
    names = list(rows)
    length = max(int(rows[n].numel()) for n in names)
    fig = new_figure(min(0.28 * length + 2.0, 10.0), 0.45 * len(names) + 0.8)
    ax = fig.subplots()
    for r, name in enumerate(names):
        values = to_numpy(rows[name].flatten())
        for c, v in enumerate(values):
            color = "#ffffff" if v < 0 else _cmap(cmap)(int(v) % 20)
            ax.add_patch(_cell(c, r, color))
            if annotate and length <= 40 and v >= 0:
                ax.text(c + 0.5, r + 0.5, f"{int(v)}", ha="center", va="center", fontsize=6.5)
    ax.set_xlim(0, length)
    ax.set_ylim(len(names), 0)
    ax.set_yticks([i + 0.5 for i in range(len(names))], names, fontsize=8)
    ax.set_xticks([])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def _cmap(name: str):
    from matplotlib import colormaps

    return colormaps[name]


def _cell(x: float, y: float, color):
    from matplotlib.patches import Rectangle

    return Rectangle((x, y), 1, 1, facecolor=color, edgecolor="white", lw=0.8)


def priority_figure(
    priorities: torch.Tensor, counts: torch.Tensor, expected: torch.Tensor, title: str = ""
) -> Figure:
    """Priorities of the stored items next to how often each was sampled.

    Bars are the observed sample counts, the line the count that P(i) =
    p_i^alpha / sum_j p_j^alpha predicts, so the two should agree.
    """
    fig = new_figure(7.0, 3.6)
    top, bottom = fig.subplots(2, 1, sharex=True)
    xs = list(range(len(priorities)))
    top.bar(xs, _as_list(priorities), color=PALETTE[1])
    top.set_ylabel("priority", fontsize=8)
    bottom.bar(xs, _as_list(counts), color=PALETTE[0], label="sampled")
    bottom.plot(xs, _as_list(expected), color=PALETTE[3], lw=1.5, label="expected")
    bottom.set_ylabel("times sampled", fontsize=8)
    bottom.set_xlabel("storage index", fontsize=8)
    bottom.legend(frameon=False, fontsize=8)
    for ax in (top, bottom):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    if title:
        fig.suptitle(title, fontsize=10)
    return fig


def advantage_panels(
    reward: torch.Tensor,
    done: torch.Tensor,
    curves: Mapping[str, torch.Tensor],
    title: str = "",
) -> Figure:
    """Rewards of one trajectory above the advantages several estimators compute for it."""
    fig = new_figure(7.0, 4.0)
    top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=[1, 2])
    r = _as_list(reward)
    top.bar(range(len(r)), r, color=PALETTE[7])
    top.set_ylabel("reward", fontsize=8)
    ends = [i for i, v in enumerate(_as_list(done)) if v > 0]
    for i, (name, values) in enumerate(curves.items()):
        bottom.plot(_as_list(values), color=PALETTE[i % len(PALETTE)], lw=1.6, label=name)
    for ax in (top, bottom):
        for x in ends:
            ax.axvline(x + 0.5, color="#999999", ls="--", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    bottom.axhline(0, color="#999999", lw=0.6)
    bottom.set_xlabel("time step (dashed: episode end)", fontsize=8)
    bottom.legend(frameon=False, fontsize=7, ncols=2)
    if title:
        fig.suptitle(title, fontsize=10)
    return fig


def histograms(
    samples: Mapping[str, torch.Tensor],
    bins: int = 60,
    xlim: tuple[float, float] | None = None,
    bounds: Sequence[float] = (),
    title: str = "",
) -> Figure:
    """Overlaid density histograms of several 1-D sample tensors, with optional bound lines."""
    fig = new_figure(6.0, 3.2)
    ax = fig.subplots()
    for i, (name, values) in enumerate(samples.items()):
        data = to_numpy(values.flatten())
        ax.hist(
            data,
            bins=bins,
            range=xlim,
            density=True,
            histtype="step",
            lw=1.6,
            color=PALETTE[i % len(PALETTE)],
            label=name,
        )
    for b in bounds:
        ax.axvline(b, color="#999999", ls="--", lw=0.8)
    ax.set_ylabel("density", fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax.set_title(title, fontsize=10)
    return fig
