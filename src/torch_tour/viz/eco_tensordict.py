"""Figures for the tensordict and torchdata topics.

Same rules as `viz.common`: take plain data (tensors, numbers, lists), return a
matplotlib `Figure` (from `new_figure`) or diagram text. Never import marimo or the
ecosystem library itself here, so `torch_tour.viz` imports without the extras.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from matplotlib.patches import Patch, Rectangle

from torch_tour.viz.common import PALETTE, new_figure

__all__ = [
    "batch_layout",
    "distribution_samples",
    "ensemble_curves",
    "file_sizes",
    "gaussian_band",
    "key_tree_mermaid",
    "keyflow_mermaid",
    "memory_bars",
    "mixture_bars",
    "pipeline_mermaid",
    "ragged_picture",
    "resume_strip",
    "worker_timeline",
]

_BATCH, _FEATURE = PALETTE[0], PALETTE[7]


def batch_layout(layout: Mapping[str, tuple[Sequence[int], int]], title: str = "") -> object:
    """One row per entry, one cell per dimension: batch dims in blue, feature dims in gray.

    `layout` maps an entry name to (full shape, number of batch dims). The
    picture shows the batch-size rule: the blue columns line up across rows.
    """
    rows = list(layout.items())
    width = max((len(shape) for _, (shape, _) in rows), default=1)
    fig = new_figure(1.2 + 0.9 * width + 1.6, 0.45 * len(rows) + 0.9)
    ax = fig.subplots()
    for r, (name, (shape, batch_dims)) in enumerate(rows):
        y = len(rows) - 1 - r
        for c, size in enumerate(shape):
            color = _BATCH if c < batch_dims else _FEATURE
            ax.add_patch(
                Rectangle((c, y + 0.1), 0.9, 0.8, facecolor=color, alpha=0.8, edgecolor="white")
            )
            ax.text(
                c + 0.45,
                y + 0.5,
                str(size),
                ha="center",
                va="center",
                color="white",
                fontsize=10,
                fontweight="bold",
            )
        ax.text(-0.15, y + 0.5, name, ha="right", va="center", fontsize=9, family="monospace")
    ax.set_xlim(-2.6, width + 0.1)
    ax.set_ylim(-0.1, len(rows) + 0.05)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 0, 0, facecolor=_BATCH, label="batch dim"))
    ax.add_patch(Rectangle((0, 0), 0, 0, facecolor=_FEATURE, label="feature dim"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=8)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def key_tree_mermaid(tree: Sequence[tuple[Sequence[str], Sequence[int]]], root: str = "td") -> str:
    """The nested keys of a tensordict as a mermaid tree; leaves show their feature shape."""
    lines = ["flowchart LR", f'  n0["{root}"]']
    ids: dict[tuple[str, ...], str] = {(): "n0"}
    for key, shape in tree:
        for depth in range(1, len(key) + 1):
            path = tuple(key[:depth])
            if path in ids:
                continue
            ids[path] = f"n{len(ids)}"
            leaf = depth == len(key)
            label = f"{path[-1]}<br/>{list(shape)}" if leaf else f"{path[-1]}"
            shape_open, shape_close = ("(", ")") if leaf else ("[", "]")
            lines.append(f'  {ids[path]}{shape_open}"{label}"{shape_close}')
            lines.append(f"  {ids[path[:-1]]} --> {ids[path]}")
    return "\n".join(lines)


def ragged_picture(lengths: Sequence[int], pad_to: int | None = None, title: str = "") -> object:
    """Variable-length samples padded to the longest: data in blue, padding in gray.

    `pad_to` is the padded length when only some samples of a batch are drawn.
    """
    longest = pad_to or (max(lengths) if lengths else 1)
    fig = new_figure(6.0, 0.28 * len(lengths) + 1.0)
    ax = fig.subplots()
    for i, n in enumerate(lengths):
        y = len(lengths) - 1 - i
        ax.barh(y, n, color=_BATCH, height=0.8)
        ax.barh(y, longest - n, left=n, color=_FEATURE, alpha=0.35, height=0.8)
    ax.set_yticks(
        range(len(lengths)), [f"sample {i}" for i in reversed(range(len(lengths)))], fontsize=8
    )
    ax.set_xlabel("length along the padded dimension")
    ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def memory_bars(values: Mapping[str, float], unit: str = "bytes", title: str = "") -> object:
    """Named sizes as horizontal bars with the number written at the end of each bar."""
    names = list(values)
    fig = new_figure(6.0, 0.45 * len(names) + 0.9)
    ax = fig.subplots()
    heights = [float(values[n]) for n in names]
    ax.barh(names, heights, color=[PALETTE[i % len(PALETTE)] for i in range(len(names))])
    ax.invert_yaxis()
    top = max(heights) if heights else 1.0
    for i, h in enumerate(heights):
        ax.text(h + top * 0.01, i, f"{h:,.0f} {unit}", va="center", fontsize=8)
    ax.set_xlim(0, top * 1.3 if top else 1)
    ax.set_xlabel(unit)
    ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def file_sizes(files: Mapping[str, int], title: str = "") -> object:
    """Bytes on disk per file of a saved tensordict: tensor data in blue, metadata in gray."""
    names = list(files)
    fig = new_figure(6.0, 0.4 * len(names) + 1.0)
    ax = fig.subplots()
    sizes = [int(files[n]) for n in names]
    colors = [_FEATURE if n.endswith(".json") else _BATCH for n in names]
    ax.barh(names, sizes, color=colors)
    ax.invert_yaxis()
    top = max(sizes) if sizes else 1
    for i, size in enumerate(sizes):
        ax.text(size + top * 0.01, i, f"{size:,} B", va="center", fontsize=8)
    ax.set_xlim(0, top * 1.25)
    ax.set_xlabel("bytes")
    handles = [Patch(color=_BATCH, label="tensor data"), Patch(color=_FEATURE, label="metadata")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def distribution_samples(
    samples: Mapping[str, Sequence[float]], bins: int = 30, title: str = ""
) -> object:
    """Overlaid histograms, one per named set of samples."""
    fig = new_figure(6.0, 3.2)
    ax = fig.subplots()
    for i, (name, values) in enumerate(samples.items()):
        ax.hist(list(values), bins=bins, alpha=0.55, color=PALETTE[i % len(PALETTE)], label=name)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    ax.set_ylabel("count")
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def ensemble_curves(
    x: Sequence[float],
    members: Sequence[Sequence[float]],
    target: Sequence[float] | None = None,
    points: tuple[Sequence[float], Sequence[float]] | None = None,
    title: str = "",
) -> object:
    """The predictions of each ensemble member on a 1-D input, with their mean."""
    fig = new_figure(6.0, 3.8)
    ax = fig.subplots()
    for i, ys in enumerate(members):
        ax.plot(
            list(x),
            list(ys),
            color=PALETTE[0],
            alpha=0.35,
            linewidth=1,
            label="members" if i == 0 else None,
        )
    if members:
        cols = list(zip(*members, strict=True))
        mean = [sum(col) / len(col) for col in cols]
        std = [
            (sum((v - m) ** 2 for v in col) / len(col)) ** 0.5
            for col, m in zip(cols, mean, strict=True)
        ]
        ax.fill_between(
            list(x),
            [m - 2 * s for m, s in zip(mean, std, strict=True)],
            [m + 2 * s for m, s in zip(mean, std, strict=True)],
            color=PALETTE[3],
            alpha=0.15,
            label="mean +- 2 std of the members",
        )
        ax.plot(list(x), mean, color=PALETTE[3], linewidth=2, label="ensemble mean")
    if target is not None:
        ax.plot(list(x), list(target), color="black", linestyle=":", linewidth=1.5, label="target")
    if points is not None:
        ax.scatter(
            list(points[0]),
            list(points[1]),
            s=10,
            color=PALETTE[2],
            label="training data",
            zorder=3,
        )
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def pipeline_mermaid(stages: Sequence[str], notes: Mapping[str, str] | None = None) -> str:
    """A linear data pipeline, source first, as mermaid text."""
    notes = notes or {}
    lines = ["flowchart LR"]
    for i, name in enumerate(stages):
        label = name + (f"<br/><small>{notes[name]}</small>" if name in notes else "")
        lines.append(f'  s{i}["{label}"]')
        if i:
            lines.append(f"  s{i - 1} --> s{i}")
    return "\n".join(lines)


def worker_timeline(events: Sequence[Mapping[str, float | int | str]], title: str = "") -> object:
    """Which worker processed which item, and when: one row per worker.

    Each event has "worker" (label), "item" (int), "start" and "end" (seconds).
    """
    workers = sorted({str(e["worker"]) for e in events})
    row = {w: i for i, w in enumerate(workers)}
    fig = new_figure(6.4, 0.5 * len(workers) + 1.1)
    ax = fig.subplots()
    for e in events:
        y = row[str(e["worker"])]
        start, end = float(e["start"]), float(e["end"])
        color = PALETTE[int(e["item"]) % 6]
        ax.barh(y, end - start, left=start, color=color, height=0.7, edgecolor="white")
        if end - start > 0:
            ax.text(
                (start + end) / 2,
                y,
                str(e["item"]),
                ha="center",
                va="center",
                fontsize=7,
                color="white",
            )
    ax.set_yticks(range(len(workers)), workers, fontsize=8)
    ax.set_xlabel("seconds since the first request")
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def mixture_bars(
    observed: Mapping[str, float], expected: Mapping[str, float], title: str = ""
) -> object:
    """Observed share of each source next to the share its weight asks for."""
    names = list(expected)
    fig = new_figure(max(4.0, 1.2 * len(names) + 1.5), 3.2)
    ax = fig.subplots()
    xs = range(len(names))
    ax.bar(
        [x - 0.2 for x in xs],
        [expected[n] for n in names],
        width=0.4,
        color=PALETTE[7],
        label="weight",
    )
    ax.bar(
        [x + 0.2 for x in xs],
        [observed.get(n, 0.0) for n in names],
        width=0.4,
        color=PALETTE[0],
        label="observed",
    )
    ax.set_xticks(list(xs), names)
    ax.set_ylabel("share of samples")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def resume_strip(
    rows: Mapping[str, Sequence[int]], split: int | None = None, title: str = ""
) -> object:
    """Batches in the order they were produced, one row per run.

    Each row lists batch ids (an int per batch). A vertical line marks where a
    checkpoint was taken, so a resumed run can be compared with an
    uninterrupted one.
    """
    names = list(rows)
    longest = max((len(v) for v in rows.values()), default=1)
    fig = new_figure(min(12.0, max(5.0, 0.42 * longest + 2.2)), 0.55 * len(names) + 1.0)
    ax = fig.subplots()
    for r, name in enumerate(names):
        y = len(names) - 1 - r
        for c, value in enumerate(rows[name]):
            ax.add_patch(
                Rectangle(
                    (c, y + 0.1),
                    0.9,
                    0.8,
                    facecolor=PALETTE[int(value) % 6],
                    alpha=0.85,
                    edgecolor="white",
                )
            )
            ax.text(
                c + 0.45, y + 0.5, str(value), ha="center", va="center", fontsize=8, color="white"
            )
        ax.text(-0.2, y + 0.5, name, ha="right", va="center", fontsize=9)
    if split is not None:
        ax.axvline(split - 0.05, color="black", linestyle="--", linewidth=1)
        ax.text(split - 0.05, len(names) + 0.05, "checkpoint", ha="center", va="bottom", fontsize=8)
    ax.set_xlim(-0.2 - 0.12 * max(len(n) for n in names), longest)
    ax.set_ylim(0, len(names) + 0.4)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def _key(k: object) -> str:
    return ".".join(k) if isinstance(k, tuple) else str(k)


def keyflow_mermaid(flow: Sequence[tuple[str, Sequence[object], Sequence[object]]]) -> str:
    """Modules as boxes and tensordict keys as rounded nodes, wired by in_keys and out_keys."""
    lines = ["flowchart LR"]
    keys: dict[str, str] = {}

    def key_node(k: object) -> str:
        name = _key(k)
        if name not in keys:
            keys[name] = f"k{len(keys)}"
            lines.append(f'  {keys[name]}(["{name}"])')
        return keys[name]

    for i, (name, ins, outs) in enumerate(flow):
        lines.append(f'  m{i}["{name}"]')
        for k in ins:
            lines.append(f"  {key_node(k)} --> m{i}")
        for k in outs:
            lines.append(f"  m{i} --> {key_node(k)}")
    return "\n".join(lines)


def gaussian_band(
    x: Sequence[float],
    loc: Sequence[float],
    scale: Sequence[float],
    data_x: Sequence[float] | None = None,
    data_y: Sequence[float] | None = None,
    true_scale: Sequence[float] | None = None,
    title: str = "",
) -> object:
    """A predicted mean with a +-2 std band over the data, and the predicted std below it."""
    import numpy as np

    xs, mu, sd = (np.asarray(list(v), dtype=float) for v in (x, loc, scale))
    fig = new_figure(6.0, 4.6)
    top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=[2.2, 1])
    if data_x is not None and data_y is not None:
        top.scatter(list(data_x), list(data_y), s=6, color=PALETTE[7], alpha=0.6, label="data")
    top.plot(xs, mu, color=PALETTE[0], linewidth=2, label="predicted mean")
    top.fill_between(
        xs, mu - 2 * sd, mu + 2 * sd, color=PALETTE[0], alpha=0.18, label="mean +- 2 std"
    )
    top.legend(frameon=False, fontsize=8, loc="upper left")
    top.spines[["top", "right"]].set_visible(False)
    bottom.plot(xs, sd, color=PALETTE[0], linewidth=2, label="predicted std")
    if true_scale is not None:
        bottom.plot(xs, list(true_scale), color="black", linestyle=":", label="true std")
    bottom.set_xlabel("x")
    bottom.set_ylabel("std")
    bottom.legend(frameon=False, fontsize=8)
    bottom.spines[["top", "right"]].set_visible(False)
    if title:
        top.set_title(title, fontsize=10)
    return fig
