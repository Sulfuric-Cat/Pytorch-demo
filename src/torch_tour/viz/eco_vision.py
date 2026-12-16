"""Figures for the torchvision topics.

Same rules as `viz.common`: take plain data (tensors, numbers, lists), return a
matplotlib `Figure` (from `new_figure`) or diagram text. Never import marimo or the
ecosystem library itself here, so `torch_tour.viz` imports without the extras.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from matplotlib.figure import Figure

from torch_tour.viz.common import PALETTE, new_figure, to_numpy

__all__ = [
    "box_layout",
    "image_panels",
    "label_matrix",
    "level_assignment",
    "scatter_labeled",
]


def _as_hwc(img: torch.Tensor) -> tuple[Any, bool]:
    """(H, W, 3) floats in [0, 1] for color, (H, W) for single-channel data."""
    t = img.detach().cpu()
    if t.ndim == 3 and t.shape[0] in (1, 3):
        t = t[0] if t.shape[0] == 1 else t.permute(1, 2, 0)
    if t.dtype == torch.uint8:
        return to_numpy(t.float() / 255.0).clip(0, 1), t.ndim == 2
    if t.dtype == torch.bool:
        return to_numpy(t.float()), True
    if t.ndim == 3:
        # Float RGB: show [0, 1] as is; anything else (normalized data) min-max scaled.
        lo, hi = float(t.min()), float(t.max())
        if lo < 0 or hi > 1:
            t = (t - lo) / (hi - lo + 1e-12)
        return to_numpy(t).clip(0, 1), False
    return to_numpy(t.float()), True


def image_panels(
    images: Mapping[str, torch.Tensor] | Sequence[tuple[str, torch.Tensor]],
    columns: int = 4,
    panel: float = 2.0,
    cmap: str = "gray",
    title_size: float = 8,
    same_scale: bool = False,
    keep_size: bool = False,
) -> Figure:
    """Titled images in a grid.

    Accepts (3, H, W) and (1, H, W) images in uint8 or float, and (H, W) maps
    (masks, label maps, feature maps), which use `cmap`. Every panel has the same
    size on screen; `keep_size=True` instead draws each image on a shared pixel
    scale (the largest image fills its panel), so a resize or a crop is visible
    as a smaller picture. A list of (title, image) pairs allows repeated titles.
    """
    pairs = list(images.items()) if isinstance(images, Mapping) else list(images)
    names = [title for title, _ in pairs]
    columns = max(1, min(columns, len(names)))
    rows = -(-len(names) // columns)
    fig = new_figure(panel * columns, (panel + 0.3) * rows)
    axes = fig.subplots(rows, columns, squeeze=False)
    biggest = max(max(img.shape[-2:]) for _, img in pairs) if keep_size else 0
    vmin = vmax = None
    if same_scale:
        flat = [img.float() for _, img in pairs if img.ndim == 2]
        if flat:
            vmin = min(float(f.min()) for f in flat)
            vmax = max(float(f.max()) for f in flat)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (name, img) in zip(axes.flat, pairs, strict=False):
        data, single = _as_hwc(img)
        h, w = data.shape[:2]
        extent = (0, w, h, 0)
        if single:
            ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, extent=extent, interpolation="nearest")
        else:
            ax.imshow(data, extent=extent, interpolation="nearest")
        if keep_size:
            ax.set_xlim(0, biggest)
            ax.set_ylim(biggest, 0)
        ax.set_title(name, fontsize=title_size)
    return fig


def label_matrix(
    labels: torch.Tensor,
    title: str = "",
    row_names: Sequence[str] | None = None,
    col_names: Sequence[str] | None = None,
) -> Figure:
    """A (rows, classes) matrix of label weights with the values written in.

    Used for soft labels after CutMix/MixUp: each row sums to one, and two
    non-zero cells show which two samples were mixed and in what proportion.
    """
    data = to_numpy(labels.float())
    rows, cols = data.shape
    fig = new_figure(1.2 + 0.62 * cols, 0.9 + 0.42 * rows)
    ax = fig.subplots()
    ax.imshow(data, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for r in range(rows):
        for c in range(cols):
            v = float(data[r, c])
            if v > 0.005:
                ax.text(
                    c,
                    r,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if v > 0.6 else "black",
                )
    ax.set_xticks(range(cols), col_names or [str(c) for c in range(cols)], fontsize=8)
    ax.set_yticks(range(rows), row_names or [f"sample {r}" for r in range(rows)], fontsize=8)
    ax.set_xlabel("class", fontsize=9)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def box_layout(
    groups: Mapping[str, torch.Tensor],
    canvas: tuple[int, int],
    scores: torch.Tensor | None = None,
    title: str = "",
    styles: Mapping[str, Mapping[str, Any]] | None = None,
    size: float = 4.2,
) -> Figure:
    """XYXY boxes drawn as rectangles, one color and line style per named group.

    `scores` (aligned with the first group) are written at each box's top-left
    corner. The y axis points down, as in image coordinates.
    """
    from matplotlib.patches import Rectangle

    h, w = canvas
    fig = new_figure(size, size * h / w + 0.3)
    ax = fig.subplots()
    styles = styles or {}
    for i, (name, boxes) in enumerate(groups.items()):
        style = {"edgecolor": PALETTE[i % len(PALETTE)], "linewidth": 1.6, "facecolor": "none"}
        style.update(styles.get(name, {}))
        for j, b in enumerate(boxes.tolist()):
            x0, y0, x1, y1 = b[:4]
            ax.add_patch(
                Rectangle((x0, y0), x1 - x0, y1 - y0, label=name if j == 0 else None, **style)
            )
            if scores is not None and i == 0 and j < len(scores):
                ax.text(
                    x0 + 1,
                    y0 + 1,
                    f"{float(scores[j]):.2f}",
                    fontsize=7,
                    va="top",
                    color=style["edgecolor"],
                )
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=7)
    if len(groups) > 1:
        ax.legend(
            fontsize=7,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.06),
            ncols=len(groups),
            frameon=False,
        )
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def level_assignment(
    boxes: torch.Tensor, levels: Sequence[int], canvas: tuple[int, int], title: str = ""
) -> Figure:
    """Boxes colored by the pyramid level they were pooled from."""
    names = sorted(set(levels))
    groups = {f"level {lv}": boxes[[i for i, x in enumerate(levels) if x == lv]] for lv in names}
    return box_layout(groups, canvas, title=title)


def scatter_labeled(
    points: Sequence[Mapping[str, Any]],
    x: str,
    y: str,
    label: str = "name",
    logx: bool = False,
    logy: bool = False,
    title: str = "",
    pareto: bool = False,
) -> Figure:
    """A labelled scatter of table rows, e.g. parameters against latency per model.

    With many points the labels collide; `pareto=True` labels (and highlights)
    only the points no other point beats on both axes (smaller x and larger y),
    which are the interesting trade-offs.
    """
    fig = new_figure(6.4, 4.2)
    ax = fig.subplots()
    xs = [float(p[x]) for p in points]
    ys = [float(p[y]) for p in points]
    front = [
        not any(
            xo <= xv and yo >= yv and (xo, yo) != (xv, yv) for xo, yo in zip(xs, ys, strict=True)
        )
        for xv, yv in zip(xs, ys, strict=True)
    ]
    labelled = front if pareto else [True] * len(points)
    colors = [PALETTE[1] if (pareto and f) else PALETTE[0] for f in front]
    ax.scatter(xs, ys, color=colors, s=22)
    for p, xv, yv, show in zip(points, xs, ys, labelled, strict=True):
        if show:
            ax.annotate(
                str(p[label]), (xv, yv), fontsize=7, xytext=(3, 3), textcoords="offset points"
            )
    if pareto:
        order = sorted((xv, yv) for xv, yv, f in zip(xs, ys, front, strict=True) if f)
        ax.plot([o[0] for o in order], [o[1] for o in order], color=PALETTE[1], linewidth=1)
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax.set_title(title, fontsize=10)
    return fig
