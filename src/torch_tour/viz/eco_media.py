"""Figures for the torchcodec and torchaudio topics.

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
    "alignment",
    "clip_timeline",
    "filterbank",
    "frame_timeline",
    "frequency_responses",
    "packet_sizes",
    "series_panels",
    "spectrograms",
    "tradeoff",
    "waveforms",
]


def _clean(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)


def _readable_log_ticks(axis) -> None:
    """Label a log axis with plain numbers (2k, 10k, 1.5M) and no crowded minor labels."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    def short(value: float, _pos: int) -> str:
        for scale, suffix in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
            if value >= scale:
                return f"{value / scale:g}{suffix}"
        return f"{value:g}"

    axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    axis.set_major_formatter(FuncFormatter(short))
    axis.set_minor_formatter(NullFormatter())


def frame_timeline(
    rows: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    duration: float,
    keyframes: Sequence[float] | None = None,
    title: str = "",
) -> Figure:
    """Which frames each call returned, as bars on a time axis.

    `rows` maps a label to (pts_seconds, duration_seconds). Each returned
    frame is drawn as a bar from its pts to pts + duration, so a frame that
    is returned twice (time resampling) shows up as overlapping bars.
    """
    names = list(rows)
    fig = new_figure(9.0, 0.45 * len(names) + 1.3)
    ax = fig.subplots()
    for i, name in enumerate(names):
        pts, dur = rows[name]
        color = PALETTE[i % len(PALETTE)]
        ax.broken_barh(
            [(p, d) for p, d in zip(pts, dur, strict=True)],
            (i - 0.35, 0.7),
            facecolors=color,
            edgecolors="white",
            linewidth=0.6,
            alpha=0.85,
        )
    if keyframes is not None:
        for k, t in enumerate(keyframes):
            ax.axvline(
                t, color="#555555", linestyle=":", linewidth=1, label="keyframe" if k == 0 else None
            )
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, duration)
    ax.set_xlabel("time (s)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def clip_timeline(samplers: Mapping[str, torch.Tensor], duration: float, title: str = "") -> Figure:
    """Clip samplers: one row per sampler, one color per clip, a dot per sampled frame.

    Each value is a (num_clips, frames_per_clip) tensor of pts in seconds. A
    line joins the frames of one clip so its span is visible.
    """
    names = list(samplers)
    fig = new_figure(9.0, 0.75 * len(names) + 1.2)
    ax = fig.subplots()
    for row, name in enumerate(names):
        pts = samplers[name].detach().cpu().double()
        clips = pts.shape[0]
        for c in range(clips):
            # Spread the clips of one sampler vertically inside its row.
            y = row + (c - (clips - 1) / 2) * min(0.6 / max(clips, 1), 0.18)
            color = PALETTE[c % len(PALETTE)]
            ax.plot(pts[c].numpy(), [y] * pts.shape[1], "-o", color=color, markersize=4, lw=1.2)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(-0.02 * duration, duration * 1.02)
    ax.axvline(duration, color="#555555", linestyle=":", linewidth=1)
    ax.set_xlabel("time (s); each color is one clip, each dot one frame")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def packet_sizes(
    rows: Sequence[Mapping[str, object]],
    x: str = "pts (s)",
    y: str = "size (bytes)",
    title: str = "",
) -> Figure:
    """Compressed packet sizes over time, keyframes highlighted.

    Keyframes are coded without reference to other frames, which is why
    they are the tall bars: everything else is coded as a difference.
    """
    fig = new_figure(9.0, 3.0)
    ax = fig.subplots()
    xs = [float(r[x]) for r in rows]
    ys = [float(r[y]) for r in rows]
    keys = [bool(r.get("keyframe", False)) for r in rows]
    width = (
        min((b - a) for a, b in zip(sorted(xs), sorted(xs)[1:], strict=False)) * 0.8
        if len(xs) > 1
        else 0.03
    )
    colors = [PALETTE[3] if k else PALETTE[0] for k in keys]
    ax.bar(xs, ys, width=width, color=colors)
    from matplotlib.patches import Patch

    ax.legend(
        handles=[Patch(color=PALETTE[3], label="keyframe"), Patch(color=PALETTE[0], label="other")],
        frameon=False,
        fontsize=8,
    )
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_yscale("log")
    _clean(ax)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def tradeoff(
    curves: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    xlabel: str,
    ylabel: str,
    labels: Mapping[str, Sequence[str]] | None = None,
    title: str = "",
    logx: bool = False,
    logy: bool = False,
) -> Figure:
    """One or more x/y curves with optional text labels on the points (e.g. size vs error)."""
    fig = new_figure(6.0, 3.8)
    ax = fig.subplots()
    for i, (name, (xs, ys)) in enumerate(curves.items()):
        color = PALETTE[i % len(PALETTE)]
        ax.plot(list(xs), list(ys), "-o", color=color, label=name, markersize=4, lw=1.6)
        for text, xv, yv in zip((labels or {}).get(name, []), xs, ys, strict=False):
            ax.annotate(str(text), (xv, yv), textcoords="offset points", xytext=(4, 4), fontsize=7)
    if logx:
        ax.set_xscale("log")
        _readable_log_ticks(ax.xaxis)
    if logy:
        ax.set_yscale("log")
        _readable_log_ticks(ax.yaxis)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    _clean(ax)
    if len(curves) > 1:
        ax.legend(frameon=False, fontsize=8)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def waveforms(
    signals: Mapping[str, torch.Tensor],
    sample_rate: float,
    title: str = "",
    seconds: tuple[float, float] | None = None,
    overlay: bool = False,
) -> Figure:
    """Waveforms over time, one panel each (or all in one panel with `overlay`).

    A (channels, samples) tensor draws one line per channel.
    """
    names = list(signals)
    panels = 1 if overlay else len(names)
    fig = new_figure(9.0, 1.5 * panels + 0.7)
    axes = fig.subplots(panels, 1, squeeze=False, sharex=True)[:, 0]
    for i, name in enumerate(names):
        ax = axes[0 if overlay else i]
        wave = signals[name].detach().cpu().double()
        wave = wave.reshape(-1, wave.shape[-1])
        t = torch.arange(wave.shape[-1], dtype=torch.float64) / sample_rate
        for c in range(wave.shape[0]):
            color = PALETTE[(i if overlay else c) % len(PALETTE)]
            label = name if overlay else (f"channel {c}" if wave.shape[0] > 1 else None)
            ax.plot(t.numpy(), wave[c].numpy(), color=color, lw=0.9, label=label, alpha=0.9)
        if not overlay:
            ax.set_title(name, fontsize=9, loc="left")
            if wave.shape[0] > 1:
                ax.legend(frameon=False, fontsize=7, loc="upper right")
        _clean(ax)
    if overlay:
        axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    if seconds is not None:
        axes[-1].set_xlim(*seconds)
    axes[-1].set_xlabel("time (s)")
    if title:
        fig.suptitle(title, fontsize=10)
    return fig


def spectrograms(
    images: Mapping[str, torch.Tensor],
    extent: tuple[float, float, float, float] | None = None,
    ylabel: str = "frequency (Hz)",
    xlabel: str = "time (s)",
    columns: int = 2,
    cmap: str = "magma",
    shared_scale: bool = True,
    vmin: float | None = None,
) -> Figure:
    """2-D time-frequency images (already in dB, or any feature matrix), low rows at the bottom.

    `extent` is (time start, time end, low, high) for labelled axes. With
    `shared_scale` all panels use one color range, so brightness compares
    across panels.
    """
    names = list(images)
    columns = min(columns, len(names))
    rows = -(-len(names) // columns)
    fig = new_figure(4.6 * columns, 2.4 * rows + 0.3)
    axes = fig.subplots(rows, columns, squeeze=False)
    data = {
        n: to_numpy(images[n].detach().cpu().double().reshape(-1, images[n].shape[-1]))
        for n in names
    }
    low = vmin if vmin is not None else min(float(d.min()) for d in data.values())
    high = max(float(d.max()) for d in data.values())
    for ax in axes.flat:
        ax.axis("off")
    for ax, name in zip(axes.flat, names, strict=False):
        ax.axis("on")
        d = data[name]
        kwargs = {"vmin": low, "vmax": high} if shared_scale else {"vmin": vmin}
        image = ax.imshow(
            d,
            origin="lower",
            aspect="auto",
            cmap=cmap,
            extent=extent,
            interpolation="nearest",
            **kwargs,
        )
        ax.set_title(name, fontsize=9, loc="left")
        ax.set_xlabel(xlabel if extent else "frame", fontsize=8)
        ax.set_ylabel(ylabel if extent else "bin", fontsize=8)
        ax.tick_params(labelsize=7)
        if not shared_scale:
            fig.colorbar(image, ax=ax, shrink=0.85)
    if shared_scale:
        fig.colorbar(image, ax=axes, shrink=0.85)
    return fig


def filterbank(
    matrix: torch.Tensor,
    x: torch.Tensor | None = None,
    xlabel: str = "frequency (Hz)",
    title: str = "",
) -> Figure:
    """Columns of a (freqs, filters) matrix as overlapping curves: mel or linear filter banks."""
    m = matrix.detach().cpu().double()
    xs = (
        x.detach().cpu().double()
        if x is not None
        else torch.arange(m.shape[0], dtype=torch.float64)
    )
    fig = new_figure(7.0, 2.8)
    ax = fig.subplots()
    for j in range(m.shape[1]):
        ax.plot(xs.numpy(), m[:, j].numpy(), color=PALETTE[j % len(PALETTE)], lw=1.0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("weight")
    _clean(ax)
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def frequency_responses(
    responses: Mapping[str, torch.Tensor],
    frequencies: torch.Tensor,
    columns: int = 4,
    cutoff: float | None = None,
    ylim: tuple[float, float] = (-40.0, 15.0),
) -> Figure:
    """Magnitude responses in dB on a log frequency axis, one small panel per filter."""
    names = list(responses)
    columns = min(columns, len(names))
    rows = -(-len(names) // columns)
    fig = new_figure(2.4 * columns, 1.8 * rows + 0.3)
    axes = fig.subplots(rows, columns, squeeze=False, sharex=True, sharey=True)
    f = frequencies.detach().cpu().double().numpy()
    for ax in axes.flat:
        ax.axis("off")
    for i, (ax, name) in enumerate(zip(axes.flat, names, strict=False)):
        ax.axis("on")
        ax.semilogx(
            f[1:], responses[name].detach().cpu().double().numpy()[1:], color=PALETTE[i % 8], lw=1.4
        )
        if cutoff is not None:
            ax.axvline(cutoff, color="#555555", linestyle=":", lw=1)
        ax.axhline(0, color="#999999", lw=0.6)
        ax.set_ylim(*ylim)
        ax.set_title(name, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, which="both")
    for ax in axes[-1]:
        ax.set_xlabel("Hz", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("dB", fontsize=8)
    return fig


def alignment(
    emission: torch.Tensor,
    labels: Sequence[str],
    spans: Sequence[Mapping[str, object]],
    title: str = "",
) -> Figure:
    """A CTC emission (frames, tokens) as a heatmap, with the aligned token spans on top."""
    e = emission.detach().cpu().double()
    fig = new_figure(9.0, 3.6)
    top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=[3, 1])
    top.imshow(
        to_numpy(e.T), origin="lower", aspect="auto", cmap="viridis", interpolation="nearest"
    )
    top.set_yticks(range(len(labels)), labels, fontsize=7)
    top.set_ylabel("token")
    for i, span in enumerate(spans):
        start, end = float(span["start"]), float(span["end"])
        color = PALETTE[i % len(PALETTE)]
        bottom.axvspan(start - 0.5, end - 0.5, color=color, alpha=0.6)
        bottom.text(
            (start + end - 1) / 2, 0.5, str(span["label"]), ha="center", va="center", fontsize=9
        )
    bottom.set_yticks([])
    bottom.set_xlabel("frame")
    bottom.set_xlim(-0.5, e.shape[0] - 0.5)
    if title:
        top.set_title(title, fontsize=10)
    return fig


def series_panels(
    panels: Sequence[Mapping[str, object]], columns: int = 2, height: float = 2.4
) -> Figure:
    """Several small line charts. Each panel is {"x": ..., "series": {name: y}, "title", "xlabel",
    "ylabel", "logy"}; `x` may be omitted to use indices."""
    columns = min(columns, len(panels))
    rows = -(-len(panels) // columns)
    fig = new_figure(4.6 * columns, height * rows + 0.2)
    axes = fig.subplots(rows, columns, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, panel in zip(axes.flat, panels, strict=False):
        ax.axis("on")
        series = panel["series"]
        for i, (name, ys) in enumerate(series.items()):  # type: ignore[union-attr]
            y = torch.as_tensor(ys, dtype=torch.float64).reshape(-1)
            x = panel.get("x")
            xs = (
                torch.as_tensor(x, dtype=torch.float64).reshape(-1)
                if x is not None
                else torch.arange(len(y))
            )
            ax.plot(xs[: len(y)].numpy(), y.numpy(), color=PALETTE[i % 8], lw=1.3, label=name)
        if panel.get("logy"):
            ax.set_yscale("log")
        ax.set_title(str(panel.get("title", "")), fontsize=9, loc="left")
        ax.set_xlabel(str(panel.get("xlabel", "")), fontsize=8)
        ax.set_ylabel(str(panel.get("ylabel", "")), fontsize=8)
        ax.tick_params(labelsize=7)
        if len(series) > 1:  # type: ignore[arg-type]
            ax.legend(frameon=False, fontsize=7)
        _clean(ax)
    return fig
