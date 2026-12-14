"""Figures for core/19 to core/25: modules, layers, attention, losses, initialization.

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
    "bars_by_layer",
    "curve_grid",
    "grouped_bars",
    "image_panels",
    "matrix_grid",
    "module_tree_mermaid",
    "packed_sequence",
    "scatter_with_fits",
    "state_trajectory",
    "token_matrix",
]


def module_tree_mermaid(rows: Sequence[Mapping[str, Any]]) -> str:
    """Mermaid flowchart of a module tree from rows with path, parent, type and counts.

    Each box shows the attribute name, the class and the number of parameters in
    that subtree, so the size of every branch can be read off the diagram.
    """
    ids = {row["path"]: f"m{i}" for i, row in enumerate(rows)}
    lines = ["flowchart TD"]
    for row in rows:
        name = row["path"].rsplit(".", 1)[-1]
        count = row["parameters in subtree"]
        label = f"<b>{name}</b><br/>{row['type']}<br/>{count:,} params"
        lines.append(f'    {ids[row["path"]]}["{label}"]')
    for row in rows:
        if row["parent"]:
            lines.append(f"    {ids[row['parent']]} --> {ids[row['path']]}")
    return "\n".join(lines)


def bars_by_layer(
    series: Mapping[str, Sequence[float]],
    labels: Sequence[str],
    logy: bool = False,
    title: str = "",
) -> Figure:
    """One small panel per quantity, all over the same layers.

    Separate panels because the quantities (an activation spread, a gradient
    norm) live on unrelated scales and would flatten each other on one axis.
    On a log scale the values are drawn as points on a line, not as bars: a bar
    has no meaningful baseline there, so its length would mislead.
    """
    names = list(series)
    fig = new_figure(max(4.5, 0.45 * len(labels) + 2.0), 1.9 * len(names) + 0.3)
    axes = fig.subplots(len(names), 1, squeeze=False, sharex=True)
    for i, (ax, name) in enumerate(zip(axes.flat, names, strict=True)):
        values = [float(v) for v in series[name]]
        color = PALETTE[i % len(PALETTE)]
        if logy and all(v > 0 for v in values):
            ax.plot(range(len(values)), values, color=color, marker="o", linewidth=1.5)
            ax.set_yscale("log")
        else:
            ax.bar(range(len(values)), values, color=color)
        ax.set_ylabel(name, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", which="both", alpha=0.25)
        ax.tick_params(labelsize=8, which="both")
    axes.flat[-1].set_xticks(range(len(labels)), labels, rotation=30, ha="right", fontsize=8)
    if title:
        fig.suptitle(title, fontsize=10)
    return fig


def curve_grid(
    panels: Mapping[str, Mapping[str, Sequence[float]]],
    x: Sequence[float] | Mapping[str, Sequence[float]],
    columns: int = 4,
    xlabel: str = "",
    ylim: tuple[float, float] | None = None,
    panel_size: tuple[float, float] = (2.5, 1.9),
    zero_lines: bool = True,
) -> Figure:
    """Many small line plots, one per panel, each with one or more named curves.

    `x` is either shared by all panels or a mapping with one x axis per panel.
    The legend is drawn once (in the first panel) when every panel has the same
    curve names, so the grid stays readable.
    """
    names = list(panels)
    columns = max(1, min(columns, len(names)))
    rows = -(-len(names) // columns)
    fig = new_figure(panel_size[0] * columns, panel_size[1] * rows)
    axes = fig.subplots(rows, columns, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    same_curves = len({tuple(p) for p in panels.values()}) == 1
    for index, (ax, name) in enumerate(zip(axes.flat, names, strict=False)):
        ax.axis("on")
        xs = x[name] if isinstance(x, Mapping) else x
        for i, (label, ys) in enumerate(panels[name].items()):
            ax.plot(
                list(xs)[: len(ys)],
                [float(v) for v in ys],
                color=PALETTE[i % len(PALETTE)],
                linewidth=1.5,
                label=label,
            )
        if zero_lines:
            ax.axhline(0, color="#999999", linewidth=0.5)
            ax.axvline(0, color="#999999", linewidth=0.5)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.set_title(name, fontsize=8.5)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        if xlabel and index >= len(names) - columns:
            ax.set_xlabel(xlabel, fontsize=8)
        curves = len(panels[name])
        if curves > 1 and (index == 0 or not same_curves):
            ax.legend(frameon=False, fontsize=6.5, loc="best")
    return fig


def matrix_grid(
    matrices: Mapping[str, torch.Tensor],
    columns: int = 4,
    cmap: str = "viridis",
    annotate: bool | None = None,
    diverging: bool = False,
    share_scale: bool = False,
    cell: float = 0.42,
    xlabel: str = "",
    ylabel: str = "",
    max_panel: float = 3.4,
    colorbar: bool = False,
) -> Figure:
    """Several 2-D tensors as heatmaps in one figure.

    `diverging=True` centers the color scale on zero (for signed data such as
    kernels and gradients). `share_scale=True` gives all panels one scale, which
    is needed whenever the panels are meant to be compared with each other.
    Values are written into the cells while the matrices are small.
    """
    names = list(matrices)
    data = {}
    for name in names:
        t = matrices[name].detach().cpu()
        t = t.reshape(1, -1) if t.ndim <= 1 else t.reshape(-1, t.shape[-1])
        data[name] = to_numpy(t.to(torch.float64))
    columns = max(1, min(columns, len(names)))
    rows = -(-len(names) // columns)
    widest = max(d.shape[1] for d in data.values())
    tallest = max(d.shape[0] for d in data.values())
    width = min(max(1.3, cell * widest + 0.5), max_panel)
    height = min(max(0.9, cell * tallest + 0.55), max_panel)
    fig = new_figure(width * columns + (0.5 if colorbar else 0), height * rows)
    axes = fig.subplots(rows, columns, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    if cmap == "viridis" and diverging:
        cmap = "RdBu_r"
    if share_scale:
        low = min(float(d.min()) for d in data.values())
        high = max(float(d.max()) for d in data.values())
    image = None
    for index, (ax, name) in enumerate(zip(axes.flat, names, strict=False)):
        d = data[name]
        if not share_scale:
            low, high = float(d.min()), float(d.max())
        lo, hi = low, high
        if diverging:
            bound = max(abs(lo), abs(hi), 1e-12)
            lo, hi = -bound, bound
        elif hi - lo < 1e-12:
            # A constant matrix has no range; widen it so the cells are not blank.
            lo, hi = lo - 0.5, hi + 0.5
        image = ax.imshow(d, cmap=cmap, vmin=lo, vmax=hi, aspect="auto", interpolation="nearest")
        show = annotate if annotate is not None else d.size <= 64
        if show:
            for r in range(d.shape[0]):
                for c in range(d.shape[1]):
                    value = float(d[r, c])
                    text = f"{value:.0f}" if value.is_integer() else f"{value:.2g}"
                    frac = (value - lo) / (hi - lo)
                    # Light text on the dark ends of the colormap, dark elsewhere.
                    dark = abs(frac - 0.5) > 0.3 if diverging else frac < 0.55
                    ax.text(
                        c,
                        r,
                        text,
                        ha="center",
                        va="center",
                        fontsize=6.5,
                        color="white" if dark else "black",
                    )
        ax.axis("on")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(name, fontsize=8.5)
        if xlabel and index >= len(names) - columns:
            ax.set_xlabel(xlabel, fontsize=8)
        if ylabel and index % columns == 0:
            ax.set_ylabel(ylabel, fontsize=8)
    if colorbar and image is not None:
        fig.colorbar(image, ax=axes, shrink=0.8)
    return fig


def token_matrix(
    weights: torch.Tensor,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    title: str = "",
    xlabel: str = "attends to (key)",
    ylabel: str = "query",
    vmax: float | None = 1.0,
) -> Figure:
    """One attention map with token labels on both axes."""
    return token_matrices({title: weights}, row_labels, col_labels, xlabel, ylabel, vmax)


def token_matrices(
    maps: Mapping[str, torch.Tensor],
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    xlabel: str = "attends to (key)",
    ylabel: str = "query",
    vmax: float | None = 1.0,
    columns: int = 4,
) -> Figure:
    """Attention maps side by side on one fixed color scale.

    The scale is fixed to [0, vmax] rather than per panel: attention rows are
    probabilities, and a per-panel scale would make a uniform (uninformative)
    map look as sharp as a peaked one.
    """
    names = list(maps)
    columns = max(1, min(columns, len(names)))
    rows = -(-len(names) // columns)
    n_rows, n_cols = len(row_labels), len(col_labels)
    width = min(max(1.9, 0.3 * n_cols + 0.9), 3.6)
    height = min(max(1.7, 0.3 * n_rows + 0.9), 3.4)
    fig = new_figure(width * columns + 0.6, height * rows)
    axes = fig.subplots(rows, columns, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    image = None
    for index, (ax, name) in enumerate(zip(axes.flat, names, strict=False)):
        d = to_numpy(maps[name].detach().cpu().to(torch.float64))
        top = vmax if vmax is not None else float(d.max())
        image = ax.imshow(d, cmap="viridis", vmin=0.0, vmax=top, aspect="auto")
        ax.axis("on")
        ax.set_xticks(range(n_cols), col_labels, fontsize=7)
        ax.set_yticks(range(n_rows), row_labels, fontsize=7)
        ax.tick_params(length=0)
        if name:
            ax.set_title(name, fontsize=8.5)
        if index >= len(names) - columns:
            ax.set_xlabel(xlabel, fontsize=8)
        if index % columns == 0:
            ax.set_ylabel(ylabel, fontsize=8)
    if image is not None:
        fig.colorbar(image, ax=axes, shrink=0.8, label="weight")
    return fig


__all__.append("token_matrices")


def grouped_bars(
    groups: Mapping[str, Mapping[str, float]],
    ylabel: str = "",
    title: str = "",
    logy: bool = False,
) -> Figure:
    """Bars for several series within each group (group names on the x axis)."""
    group_names = list(groups)
    series = list(next(iter(groups.values())))
    fig = new_figure(max(4.5, 0.9 * len(group_names) + 2.0), 3.2)
    ax = fig.subplots()
    width = 0.8 / len(series)
    for i, name in enumerate(series):
        xs = [g + i * width - 0.4 + width / 2 for g in range(len(group_names))]
        ax.bar(
            xs,
            [float(groups[g][name]) for g in group_names],
            width=width,
            label=name,
            color=PALETTE[i % len(PALETTE)],
        )
    ax.set_xticks(range(len(group_names)), group_names, rotation=20, ha="right", fontsize=8)
    if logy:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def scatter_with_fits(
    x: torch.Tensor,
    y: torch.Tensor,
    fits: Mapping[str, Sequence[float]],
    fit_x: Sequence[float],
    highlight: torch.Tensor | None = None,
    xlabel: str = "x",
    ylabel: str = "y",
    title: str = "",
) -> Figure:
    """Data points with fitted curves on top; `highlight` marks special points (outliers)."""
    fig = new_figure(6.0, 3.8)
    ax = fig.subplots()
    xs, ys = to_numpy(x.flatten()), to_numpy(y.flatten())
    if highlight is not None:
        mask = to_numpy(highlight.flatten()) > 0.5
        ax.scatter(xs[~mask], ys[~mask], s=12, color="#999999", label="data")
        ax.scatter(xs[mask], ys[mask], s=28, color="black", marker="x", label="outliers")
    else:
        ax.scatter(xs, ys, s=12, color="#999999", label="data")
    for i, (name, values) in enumerate(fits.items()):
        ax.plot(list(fit_x), list(values), color=PALETTE[i % len(PALETTE)], linewidth=2, label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def packed_sequence(
    padded: torch.Tensor,
    lengths: Sequence[int],
    batch_sizes: Sequence[int],
    sorted_indices: Sequence[int] | None = None,
) -> Figure:
    """A padded batch (rows are sequences, columns time steps) next to its packed form.

    Real elements are colored by time step and numbered in the order
    `PackedSequence.data` stores them; padding cells are left gray. The bars
    underneath are `batch_sizes`: how many sequences are still alive at each step.
    `sorted_indices` is the packed row order (longest sequence first); within a
    time step the data follows that order, not the order of the rows drawn here.
    """
    from matplotlib.patches import Rectangle

    n, steps = len(lengths), int(max(lengths))
    fig = new_figure(max(4.5, 0.55 * steps + 2.2), 0.5 * n + 2.4)
    top, bottom = fig.subplots(2, 1, height_ratios=[max(n, 2), 1.6], sharex=True)
    order = 0
    index = {}
    if sorted_indices is None:
        sorted_indices = sorted(range(n), key=lambda r: -lengths[r])
    for t in range(steps):
        for row in sorted_indices:
            if lengths[row] > t:
                index[(row, t)] = order
                order += 1
    for row in range(n):
        for t in range(steps):
            real = lengths[row] > t
            color = PALETTE[t % len(PALETTE)] if real else "#DDDDDD"
            top.add_patch(
                Rectangle(
                    (t, row), 1, 1, facecolor=color, edgecolor="white", alpha=0.6 if real else 1
                )
            )
            value = float(padded[row, t].flatten()[0])
            label = f"#{index[(row, t)]}\n{value:.2g}" if real else "pad"
            top.text(t + 0.5, row + 0.5, label, ha="center", va="center", fontsize=7)
    top.set_xlim(0, steps)
    top.set_ylim(n, 0)
    top.set_yticks([r + 0.5 for r in range(n)], [f"seq {r} (len {lengths[r]})" for r in range(n)])
    top.tick_params(length=0, labelsize=8)
    top.set_title("padded batch; #k is the position in PackedSequence.data", fontsize=9)
    for side in ("top", "right", "bottom", "left"):
        top.spines[side].set_visible(False)
    bottom.bar(
        [t + 0.5 for t in range(len(batch_sizes))],
        [int(b) for b in batch_sizes],
        width=0.8,
        color=[PALETTE[t % len(PALETTE)] for t in range(len(batch_sizes))],
        alpha=0.6,
    )
    for t, b in enumerate(batch_sizes):
        bottom.text(t + 0.5, int(b), str(int(b)), ha="center", va="bottom", fontsize=8)
    bottom.set_ylim(0, max(int(b) for b in batch_sizes) * 1.35)
    bottom.set_xticks([t + 0.5 for t in range(steps)], [f"t={t}" for t in range(steps)], fontsize=8)
    bottom.set_ylabel("batch_sizes", fontsize=8)
    bottom.spines[["top", "right"]].set_visible(False)
    bottom.tick_params(labelsize=8)
    return fig


def image_panels(
    images: Mapping[str, torch.Tensor],
    columns: int = 4,
    panel: float = 1.9,
    value_range: tuple[float, float] | None = None,
    cmap: str = "gray",
) -> Figure:
    """Grayscale images side by side, with titles.

    With `value_range` every panel uses the same black and white points, so
    brightness differences between panels are real. Without it each panel is
    stretched to its own range, which suits filter outputs with different scales.
    """
    names = list(images)
    columns = max(1, min(columns, len(names)))
    rows = -(-len(names) // columns)
    fig = new_figure(panel * columns, (panel + 0.25) * rows)
    axes = fig.subplots(rows, columns, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, name in zip(axes.flat, names, strict=False):
        d = to_numpy(images[name].detach().cpu().to(torch.float64))
        lo, hi = value_range if value_range is not None else (float(d.min()), float(d.max()))
        if hi - lo < 1e-12:
            hi = lo + 1.0
        ax.imshow(d, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_title(name, fontsize=8)
    return fig


def state_trajectory(signal: torch.Tensor, states: Mapping[str, torch.Tensor]) -> Figure:
    """An input signal over time with one heatmap (unit x time) per recorded state below it.

    All panels share the time axis, so a bump in the input can be followed down
    into the units that react to it. The color scale is symmetric around zero.
    """
    names = list(states)
    units = max(int(states[n].shape[0]) for n in names)
    fig = new_figure(7.0, 1.3 + len(names) * min(2.6, 0.5 + 0.17 * units))
    axes = fig.subplots(
        1 + len(names), 1, sharex=True, height_ratios=[1.0] + [2.2] * len(names), squeeze=False
    )
    steps = signal.numel()
    top = axes[0, 0]
    top.plot(range(steps), to_numpy(signal), color=PALETTE[0], linewidth=1.6)
    top.set_ylabel("input", fontsize=8)
    top.spines[["top", "right"]].set_visible(False)
    top.tick_params(labelsize=7)
    top.grid(alpha=0.25)
    for ax, name in zip(axes[1:, 0], names, strict=True):
        d = to_numpy(states[name].detach().cpu().to(torch.float64))
        bound = max(float(abs(d).max()), 1e-12)
        image = ax.imshow(
            d,
            cmap="RdBu_r",
            vmin=-bound,
            vmax=bound,
            aspect="auto",
            interpolation="nearest",
            extent=(-0.5, steps - 0.5, d.shape[0] - 0.5, -0.5),
        )
        ax.set_ylabel(f"{name}\n(unit)", fontsize=8)
        ax.tick_params(labelsize=7)
        fig.colorbar(image, ax=ax, shrink=0.85, pad=0.01)
    axes[-1, 0].set_xlabel("time step", fontsize=8)
    return fig


def transformer_block_mermaid(norm_first: bool, decoder: bool = False) -> str:
    """Mermaid diagram of one encoder (or decoder) layer, post-LN or pre-LN.

    The residual connections are drawn as the bypass edges into each "+" node,
    which makes the one difference between the two variants visible: whether
    the LayerNorm sits on the bypassed main path (post-LN) or only on the
    branch (pre-LN).
    """
    blocks = [("self-attention", "self_attn")]
    if decoder:
        blocks.append(("cross-attention<br/>(keys, values = memory)", "multihead_attn"))
    blocks.append(("feed-forward<br/>linear1, activation, linear2", "linear1 / linear2"))
    lines = ["flowchart TD", '    x0(["input"])']
    previous = "x0"
    for i, (label, attr) in enumerate(blocks, start=1):
        norm, branch, add = f"n{i}", f"b{i}", f"a{i}"
        lines.append(f'    {norm}["norm{i} (LayerNorm)"]')
        lines.append(f'    {branch}["{label}<br/><i>{attr}</i>"]')
        lines.append(f'    {add}(("+"))')
        if norm_first:
            # Pre-LN: normalize the branch input only; the bypass stays untouched.
            lines += [
                f"    {previous} --> {norm} --> {branch} --> {add}",
                f"    {previous} -- residual --> {add}",
            ]
            previous = add
        else:
            # Post-LN: add first, then normalize the sum that flows on.
            lines += [
                f"    {previous} --> {branch} --> {add}",
                f"    {previous} -- residual --> {add}",
                f"    {add} --> {norm}",
            ]
            previous = norm
    lines.append('    out(["output"])')
    lines.append(f"    {previous} --> out")
    return "\n".join(lines)


__all__.append("transformer_block_mermaid")


def block_mask_view(mask: torch.Tensor, blocks: torch.Tensor, title: str = "") -> Figure:
    """A dense attention mask with its BlockMask grid drawn on top.

    `blocks` holds one code per block: 2 = every pair allowed (full), 1 = some
    allowed (partial: the kernel still evaluates the mask inside), 0 = none
    (the kernel skips the block). Block colors come from a fixed three-way
    legend rather than a color scale, because the codes are categories.
    """
    from matplotlib.patches import Patch, Rectangle

    m = to_numpy(mask.detach().cpu().to(torch.float64))
    b = to_numpy(blocks.detach().cpu())
    rows, cols = b.shape
    bh, bw = m.shape[0] / rows, m.shape[1] / cols
    fig = new_figure(5.6, 4.6)
    ax = fig.subplots()
    ax.imshow(m, cmap="Greys", vmin=0, vmax=1.6, interpolation="nearest")
    styles = {
        2: ("full", PALETTE[2], 0.30),
        1: ("partial", PALETTE[1], 0.25),
        0: ("skipped", "#FFFFFF", 0.0),
    }
    for r in range(rows):
        for c in range(cols):
            _, color, alpha = styles[int(b[r, c])]
            ax.add_patch(
                Rectangle(
                    (c * bw - 0.5, r * bh - 0.5),
                    bw,
                    bh,
                    facecolor=color,
                    alpha=alpha,
                    edgecolor="#555555",
                    linewidth=0.8,
                )
            )
    handles = [
        Patch(facecolor=color if code else "#FFFFFF", edgecolor="#555555", label=name)
        for code, (name, color, _) in styles.items()
    ]
    ax.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8
    )
    ax.set_xlabel("key position", fontsize=8)
    ax.set_ylabel("query position", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(title or "allowed pairs (dark) and blocks", fontsize=9)
    return fig


__all__.append("block_mask_view")


def loss_grid(
    panels: Mapping[str, Mapping[str, Sequence[float]]],
    x: Mapping[str, Sequence[float]],
    xlabels: Mapping[str, str],
    columns: int = 3,
    clip: float | None = 8.0,
) -> Figure:
    """One small panel per loss, each with its own x axis and x label.

    The y axis is cut at `clip` so that the exponential tails of some losses
    (Poisson, cross entropy at extreme logits) do not flatten the interesting
    region near the minimum; cut curves simply leave the panel.
    """
    names = list(panels)
    columns = max(1, min(columns, len(names)))
    rows = -(-len(names) // columns)
    fig = new_figure(3.0 * columns, 2.35 * rows)
    axes = fig.subplots(rows, columns, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, name in zip(axes.flat, names, strict=False):
        ax.axis("on")
        xs = [float(v) for v in x[name]]
        top = 0.0
        for i, (label, ys) in enumerate(panels[name].items()):
            values = [float(v) for v in ys]
            top = max(top, max(values))
            ax.plot(xs, values, color=PALETTE[i % len(PALETTE)], linewidth=1.6, label=label)
        if clip is not None and top > clip:
            ax.set_ylim(top=clip)
        ax.set_ylim(bottom=min(0.0, ax.get_ylim()[0]))
        ax.axhline(0, color="#999999", linewidth=0.5)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel(xlabels.get(name, ""), fontsize=7.5)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        if len(panels[name]) > 1:
            ax.legend(frameon=False, fontsize=6.5, loc="best")
    return fig


__all__.append("loss_grid")


def labeled_heatmap(
    values: torch.Tensor,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    title: str = "",
    colorbar_label: str = "",
    fmt: str = "{:.2g}",
    diverging: bool = False,
    annotations: Sequence[Sequence[str]] | None = None,
) -> Figure:
    """A table of numbers as a heatmap with row and column labels and the values written in.

    `diverging=True` centers the colors on zero, which suits log-scaled ratios
    (0 = "just right", positive = too large, negative = too small).
    `annotations` replaces the printed numbers with custom text per cell.
    """
    d = to_numpy(values.detach().cpu().to(torch.float64))
    rows, cols = d.shape
    fig = new_figure(1.6 + 1.05 * cols, 0.9 + 0.42 * rows)
    ax = fig.subplots()
    finite = d[abs(d) < float("inf")]
    if diverging:
        bound = max(float(abs(finite).max()) if finite.size else 1.0, 1e-12)
        lo, hi, cmap = -bound, bound, "RdBu_r"
    else:
        lo = float(finite.min()) if finite.size else 0.0
        hi = float(finite.max()) if finite.size else 1.0
        cmap = "viridis"
    image = ax.imshow(d, cmap=cmap, vmin=lo, vmax=hi, aspect="auto", interpolation="nearest")
    for r in range(rows):
        for c in range(cols):
            text = annotations[r][c] if annotations is not None else fmt.format(float(d[r, c]))
            frac = (float(d[r, c]) - lo) / (hi - lo) if hi > lo else 0.5
            dark = abs(frac - 0.5) > 0.3 if diverging else frac < 0.55
            ax.text(
                c, r, text, ha="center", va="center", fontsize=7, color="white" if dark else "black"
            )
    ax.set_xticks(range(cols), col_labels, fontsize=8)
    ax.set_yticks(range(rows), row_labels, fontsize=8)
    ax.tick_params(length=0)
    if title:
        ax.set_title(title, fontsize=9)
    fig.colorbar(image, ax=ax, shrink=0.85, label=colorbar_label)
    return fig


__all__.append("labeled_heatmap")
