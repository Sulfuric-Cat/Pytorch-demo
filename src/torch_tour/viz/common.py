"""Figures and diagrams used by many topics.

Everything here returns plain objects (a matplotlib `Figure`, or mermaid text),
never touches global pyplot state and never imports marimo. That keeps the
functions usable in tests and safe when several notebooks render at once.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from matplotlib.figure import Figure

# Categorical colors chosen to stay distinguishable for common color-vision
# deficiencies (Okabe-Ito), and readable on light and dark notebook themes.
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#999999"]


def new_figure(width: float = 6.0, height: float = 3.6) -> Figure:
    # Figure() instead of plt.figure(): no global registry, so nothing leaks
    # between reactive re-runs and no GUI backend is ever needed.
    return Figure(figsize=(width, height), layout="constrained")


def to_numpy(t: torch.Tensor):
    return t.detach().to("cpu", torch.float64 if not t.is_complex() else t.dtype).numpy()


def tensor_heatmap(
    tensor: torch.Tensor, title: str = "", annotate: bool | None = None, cmap: str = "viridis"
) -> Figure:
    """A 1-D or 2-D tensor as a grid of cells, with values written in when small."""
    t = tensor.detach().cpu()
    if t.is_complex():
        t = t.abs()
    if t.ndim == 0:
        t = t.reshape(1, 1)
    elif t.ndim == 1:
        t = t.unsqueeze(0)
    elif t.ndim > 2:
        t = t.reshape(-1, t.shape[-1])
    data = to_numpy(t.to(torch.float64))
    rows, cols = data.shape
    fig = new_figure(min(1.0 + 0.6 * cols, 9.0), min(0.9 + 0.5 * rows, 6.0))
    ax = fig.subplots()
    image = ax.imshow(data, cmap=cmap, aspect="auto")
    if annotate is None:
        annotate = rows * cols <= 64
    if annotate:
        middle = (data.max() + data.min()) / 2
        for r in range(rows):
            for c in range(cols):
                value = data[r, c]
                text = f"{value:.0f}" if float(value).is_integer() else f"{value:.2g}"
                ax.text(
                    c,
                    r,
                    text,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if value < middle else "black",
                )
    else:
        fig.colorbar(image, ax=ax, shrink=0.8)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def heatmap_grid(tensors: Mapping[str, torch.Tensor], columns: int = 4) -> Figure:
    """Several small tensors side by side, one titled panel each.

    Each panel has its own color scale, anchored at zero so that a constant
    tensor of ones looks different from a tensor of zeros. Values are written
    into the cells while they still fit.
    """
    names = list(tensors)
    rows = -(-len(names) // columns)
    fig = new_figure(2.6 * columns, 1.9 * rows)
    axes = fig.subplots(rows, columns, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, name in zip(axes.flat, names, strict=False):
        t = tensors[name].detach().cpu()
        if t.is_complex():
            t = t.abs()
        t = t.reshape(1, -1) if t.ndim <= 1 else t.reshape(-1, t.shape[-1])
        data = to_numpy(t.to(torch.float64))
        low, high = min(0.0, float(data.min())), max(1.0, float(data.max()))
        ax.imshow(data, cmap="viridis", aspect="auto", vmin=low, vmax=high)
        if data.size <= 36:
            for (r, c), value in _cells(data):
                text = f"{value:.0f}" if float(value).is_integer() else f"{value:.2f}"
                dark = (value - low) / (high - low) < 0.6
                ax.text(
                    c,
                    r,
                    text,
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="white" if dark else "black",
                )
        ax.set_title(name, fontsize=9)
        ax.axis("on")
        ax.set_xticks([])
        ax.set_yticks([])
    return fig


def _cells(data):
    for r in range(data.shape[0]):
        for c in range(data.shape[1]):
            yield (r, c), data[r, c]


def category_matrix(
    labels: Sequence[Sequence[str]],
    row_names: Sequence[str],
    col_names: Sequence[str],
    title: str = "",
) -> Figure:
    """A table of categorical cells (for example result dtypes), one color per category."""
    categories = sorted({cell for row in labels for cell in row})
    index = {c: i for i, c in enumerate(categories)}
    n_rows, n_cols = len(row_names), len(col_names)
    fig = new_figure(1.4 + 0.75 * n_cols, 1.0 + 0.42 * n_rows)
    ax = fig.subplots()
    for r in range(n_rows):
        for c in range(n_cols):
            cell = labels[r][c]
            color = PALETTE[index[cell] % len(PALETTE)]
            ax.add_patch(_rect(c, r, color))
            ax.text(c + 0.5, r + 0.5, cell, ha="center", va="center", fontsize=7)
    ax.set_xlim(0, n_cols)
    ax.set_ylim(n_rows, 0)
    ax.set_xticks([i + 0.5 for i in range(n_cols)], col_names, rotation=45, ha="left", fontsize=8)
    ax.xaxis.tick_top()
    ax.set_yticks([i + 0.5 for i in range(n_rows)], row_names, fontsize=8)
    ax.tick_params(length=0)
    if title:
        ax.set_xlabel(title, fontsize=10)
    return fig


def _rect(x: float, y: float, color: str):
    from matplotlib.patches import Rectangle

    return Rectangle((x, y), 1, 1, facecolor=color, edgecolor="white", alpha=0.55)


def line_chart(
    series: Mapping[str, Sequence[float]],
    x: Sequence[float] | None = None,
    xlabel: str = "step",
    ylabel: str = "",
    title: str = "",
    logy: bool = False,
) -> Figure:
    """One or more curves over a shared x axis: loss, accuracy, learning rate."""
    fig = new_figure()
    ax = fig.subplots()
    for i, (name, values) in enumerate(series.items()):
        xs = x if x is not None else range(1, len(values) + 1)
        ax.plot(
            list(xs)[: len(values)],
            list(values),
            label=name,
            color=PALETTE[i % len(PALETTE)],
            linewidth=1.8,
        )
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=8)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def bar_chart(
    values: Mapping[str, float],
    ylabel: str = "",
    title: str = "",
    logy: bool = False,
    horizontal: bool = False,
) -> Figure:
    """A few named numbers side by side, for before/after comparisons."""
    names, heights = list(values), [float(v) for v in values.values()]
    fig = new_figure(
        max(3.5, 0.9 * len(names) + 1.5) if not horizontal else 6.0,
        3.2 if not horizontal else 0.4 * len(names) + 1.2,
    )
    ax = fig.subplots()
    if horizontal:
        ax.barh(names, heights, color=PALETTE[0])
        ax.invert_yaxis()
        ax.set_xlabel(ylabel)
        if logy:
            ax.set_xscale("log")
    else:
        ax.bar(names, heights, color=PALETTE[0])
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", labelrotation=30)
        if logy:
            ax.set_yscale("log")
    ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


@torch.no_grad()
def decision_boundary(
    model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, resolution: int = 120, title: str = ""
) -> Figure:
    """Class regions of a 2-D classifier with the data points on top."""
    device = next(model.parameters()).device
    lo, hi = x.min(0).values - 0.5, x.max(0).values + 0.5
    xs = torch.linspace(float(lo[0]), float(hi[0]), resolution)
    ys = torch.linspace(float(lo[1]), float(hi[1]), resolution)
    grid = torch.cartesian_prod(xs, ys)
    was_training = model.training
    model.eval()
    predicted = model(grid.to(device)).argmax(dim=-1).reshape(resolution, resolution).T.cpu()
    model.train(was_training)

    fig = new_figure(4.8, 4.0)
    ax = fig.subplots()
    classes = int(max(int(predicted.max()), int(y.max()))) + 1
    from matplotlib.colors import ListedColormap

    cmap = ListedColormap(PALETTE[:classes])
    ax.contourf(
        xs.numpy(),
        ys.numpy(),
        predicted.numpy(),
        levels=[i - 0.5 for i in range(classes + 1)],
        cmap=cmap,
        alpha=0.25,
    )
    ax.scatter(
        x[:, 0].cpu(),
        x[:, 1].cpu(),
        c=y.cpu(),
        cmap=cmap,
        vmin=0,
        vmax=classes - 1,
        s=10,
        edgecolors="white",
        linewidths=0.3,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def image_grid(
    images: torch.Tensor, columns: int = 8, titles: Sequence[str] | None = None, cmap: str = "gray"
) -> Figure:
    """A batch of images (N, C, H, W) or (N, H, W) as a grid. Values are min-max scaled per image."""
    imgs = images.detach().cpu().float()
    if imgs.ndim == 3:
        imgs = imgs.unsqueeze(1)
    n = imgs.shape[0]
    columns = min(columns, n)
    rows = -(-n // columns)
    fig = new_figure(1.2 * columns, 1.2 * rows + (0.2 if titles else 0))
    axes = fig.subplots(rows, columns, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for i in range(n):
        img = imgs[i]
        img = (img - img.min()) / (img.max() - img.min() + 1e-12)
        ax = axes.flat[i]
        if img.shape[0] == 1:
            ax.imshow(img[0].numpy(), cmap=cmap, vmin=0, vmax=1)
        else:
            ax.imshow(img[:3].permute(1, 2, 0).numpy())
        if titles:
            ax.set_title(str(titles[i]), fontsize=7)
    return fig


def autograd_mermaid(
    output: torch.Tensor, names: Mapping[str, torch.Tensor] | None = None, limit: int = 60
) -> str:
    """The autograd graph behind `output` as mermaid flowchart text.

    Walks `grad_fn.next_functions` from the output back to the leaves. Mermaid is
    used instead of Graphviz because marimo renders it without any system binary.
    """
    names = names or {}
    leaf_names = {id(t): n for n, t in names.items()}
    lines = ["flowchart BT"]
    seen: dict[int, str] = {}

    def node_id(fn) -> str:
        if id(fn) not in seen:
            seen[id(fn)] = f"n{len(seen)}"
            label = type(fn).__name__
            if hasattr(fn, "variable"):  # AccumulateGrad holds the leaf tensor
                var = fn.variable
                shape = "x".join(map(str, var.shape)) or "scalar"
                label = f"{leaf_names.get(id(var), 'leaf')}<br/>({shape})"
                lines.append(f'    {seen[id(fn)]}(["{label}"])')
            else:
                lines.append(f'    {seen[id(fn)]}["{label}"]')
        return seen[id(fn)]

    if output.grad_fn is None:
        return 'flowchart BT\n    n0(["no graph: requires_grad is False"])'
    stack = [output.grad_fn]
    visited: set[int] = set()
    while stack and len(seen) < limit:
        fn = stack.pop()
        if id(fn) in visited:
            continue
        visited.add(id(fn))
        target = node_id(fn)
        for parent, _ in fn.next_functions:
            if parent is not None:
                lines.append(f"    {node_id(parent)} --> {target}")
                stack.append(parent)
    return "\n".join(lines)
