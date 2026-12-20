"""visualize_timeseries_attr on a bump detector

From torch-tour captum/03, NoiseTunnel, baselines and visualization. Runs on its own; needs captum, matplotlib, torch.

Generated from src/torch_tour/ecosystem/captum/t03_noise_visualization.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Iterator
from typing import Any

import captum.attr as attr
import captum.attr._utils.visualization as visualization
import torch
from matplotlib.figure import Figure
from torch import nn


@contextlib.contextmanager
def one_thread() -> Iterator[None]:
    """Run tiny-model code on a single thread, then restore the setting.

    For tensors this small the thread pool costs more than the arithmetic, and
    on a busy machine the hand-offs stall: 60 training steps of the CNN below
    took 0.4 s on one thread and 8 s on four while other processes were busy.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@contextlib.contextmanager
def quiet() -> Iterator[None]:
    """Hide Captum's informational UserWarnings for the enclosed code.

    Captum warns every time it sets requires_grad on an input or hooks a
    ReLU. The messages are true but repeat dozens of times in a gallery.
    catch_warnings restores the warning filters on exit.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        yield


@contextlib.contextmanager
def pyplot_untouched() -> Iterator[None]:
    """Close any pyplot figure that the enclosed code opens as a side effect.

    Some Captum helpers call `plt.subplots_adjust` or `plt.xlim` even when
    given their own figure, which silently creates a pyplot figure. Left
    open, it leaks memory and may pop up in a notebook later.
    """
    from matplotlib import pyplot as plt

    before = set(plt.get_fignums())
    try:
        yield
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)


@contextlib.contextmanager
def matplotlib_get_cmap_shim() -> Iterator[None]:
    """Give `matplotlib.cm` back the `get_cmap` that matplotlib 3.9 removed.

    captum 0.9.0's visualize_timeseries_attr still calls `cm.get_cmap`, which
    raises AttributeError on current matplotlib. The shim forwards to the
    `matplotlib.colormaps` registry and is removed again on exit.
    """
    import matplotlib
    from matplotlib import cm

    added = not hasattr(cm, "get_cmap")
    if added:
        cm.get_cmap = matplotlib.colormaps.get_cmap  # type: ignore[attr-defined]
    try:
        yield
    finally:
        if added:
            del cm.get_cmap


def _bump_signals(n: int, length: int = 64, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Two-channel noise with a bump in one channel; the label says which."""
    g = torch.Generator().manual_seed(seed)
    x = 0.3 * torch.randn(n, 2, length, generator=g)
    y = torch.randint(0, 2, (n,), generator=g)
    t = torch.arange(length).float()
    for i in range(n):
        centre = float(torch.randint(10, length - 10, (1,), generator=g))
        x[i, int(y[i])] += 2 * torch.exp(-((t - centre) ** 2) / 8)
    return x, y


def timeseries_visualization(
    method: str = "overlay_individual", index: int = 0, seed: int = 0
) -> dict[str, Any]:
    """Which time steps decide which channel has the bump?

    A small 1-D CNN learns to tell the channels apart; Integrated Gradients
    then highlights the bump. visualize_timeseries_attr draws the signal and
    shades each time step by its attribution: one panel per channel
    (overlay_individual), all channels in one panel (overlay_combined), or a
    line colored by attribution (colored_graph).
    """
    x, y = _bump_signals(256, seed=seed)
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Conv1d(2, 8, 7, padding=3),
        nn.ReLU(),
        nn.AdaptiveMaxPool1d(1),
        nn.Flatten(),
        nn.Linear(8, 2),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    with one_thread():
        for _ in range(60):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x), y).backward()
            optimizer.step()
        model.eval()
        x_val, y_val = _bump_signals(64, seed=seed + 1000)
        with torch.no_grad():
            accuracy = float((model(x_val).argmax(1) == y_val).float().mean())
        signal = x_val[index : index + 1]
        with quiet():
            attribution = attr.IntegratedGradients(model).attribute(
                signal, target=int(y_val[index])
            )
    figure = Figure(figsize=(7, 3.4))
    # One panel per channel, except overlay_combined which draws all in one.
    combined = method == "overlay_combined"
    axes = figure.subplots() if combined else figure.subplots(2, 1, sharex=True)
    with pyplot_untouched(), matplotlib_get_cmap_shim():
        visualization.visualize_timeseries_attr(
            # Channels first here; channels_last=False tells Captum so.
            attribution[0].detach().numpy(),
            signal[0].numpy(),
            method=method,
            sign="absolute_value",
            channels_last=False,
            channel_labels=["channel 0", "channel 1"],
            plt_fig_axis=(figure, axes),
            use_pyplot=False,
            show_colorbar=False,
        )
    # Captum sets the x limits with pyplot's plt.xlim, which lands on a
    # throwaway pyplot figure, not on ours; set them where they belong.
    first = axes if combined else axes[0]
    first.set_xlim(0, signal.shape[-1] - 1)
    return {
        "figure": figure,
        "true channel": int(y_val[index]),
        "attribution per channel (sum |.|)": attribution[0].abs().sum(-1).tolist(),
        "validation accuracy": accuracy,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(timeseries_visualization())
