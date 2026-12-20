"""Every SummaryWriter method

From torch-tour core/28, Training loop, live curves and TensorBoard. Runs on its own; needs matplotlib, torch.

Generated from src/torch_tour/core/t28_training_loop.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any

import torch
from matplotlib.figure import Figure
from torch import nn
from torch.utils.tensorboard import SummaryWriter


def runs_root() -> Path:
    """Folder that holds all TensorBoard runs (override with TORCH_TOUR_RUNS)."""
    return Path(os.environ.get("TORCH_TOUR_RUNS", "runs")).resolve()


def make_writer(topic_id: str, run: str | None = None, root: Path | None = None) -> SummaryWriter:
    """A SummaryWriter at <root>/<topic>/<run>.

    A timestamped run name keeps repeated runs apart, so TensorBoard overlays
    their curves instead of mixing their points into one line.
    """
    run = run or time.strftime("%Y%m%d-%H%M%S")
    log_dir = (root or runs_root()) / topic_id.replace("/", "-") / run
    return SummaryWriter(log_dir=str(log_dir))


def _generator(seed: int) -> torch.Generator:
    # A private Generator keeps the global RNG untouched, so calling a data
    # helper never changes the random numbers of the demo that called it.
    return torch.Generator().manual_seed(seed)


def moons(n: int = 400, noise: float = 0.15, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Two interleaving half circles: the classic non-linear 2-class problem."""
    g = _generator(seed)
    half = n // 2
    t = torch.rand(half, generator=g) * math.pi
    upper = torch.stack([torch.cos(t), torch.sin(t)], dim=1)
    lower = torch.stack([1 - torch.cos(t), 0.5 - torch.sin(t)], dim=1)
    x = torch.cat([upper, lower]) + noise * torch.randn(2 * half, 2, generator=g)
    y = torch.cat([torch.zeros(half), torch.ones(half)]).long()
    return x, y


def spirals(
    n: int = 600, classes: int = 3, noise: float = 0.2, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Interleaved spiral arms: needs a deeper model than moons."""
    g = _generator(seed)
    per = n // classes
    xs, ys = [], []
    for c in range(classes):
        r = torch.linspace(0.05, 1.0, per)
        theta = (
            torch.linspace(0, 4, per)
            + c * 2 * math.pi / classes
            + noise * torch.randn(per, generator=g)
        )
        xs.append(torch.stack([r * torch.sin(theta), r * torch.cos(theta)], dim=1))
        ys.append(torch.full((per,), c))
    return torch.cat(xs), torch.cat(ys).long()


def blobs(
    n: int = 300, classes: int = 3, dim: int = 2, spread: float = 0.6, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gaussian clusters with centers on a circle (in the first two dimensions)."""
    g = _generator(seed)
    per = n // classes
    angles = torch.arange(classes) * 2 * math.pi / classes
    centers = torch.zeros(classes, dim)
    centers[:, 0], centers[:, 1] = 2 * torch.cos(angles), 2 * torch.sin(angles)
    x = torch.cat(
        [centers[c] + spread * torch.randn(per, dim, generator=g) for c in range(classes)]
    )
    y = torch.arange(classes).repeat_interleave(per)
    return x, y


def shapes_images(
    n: int = 256, size: int = 16, noise: float = 0.1, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tiny grayscale images of three shapes (0 horizontal bar, 1 vertical bar, 2 square).

    Small enough for a CNN to learn in a second, and simple enough that the
    learned filters are recognisable as edge detectors.
    """
    g = _generator(seed)
    images = torch.zeros(n, 1, size, size)
    labels = torch.randint(0, 3, (n,), generator=g)
    for i, label in enumerate(labels.tolist()):
        r = int(torch.randint(2, size - 6, (1,), generator=g))
        c = int(torch.randint(2, size - 6, (1,), generator=g))
        if label == 0:
            images[i, 0, r : r + 2, 1 : size - 1] = 1.0
        elif label == 1:
            images[i, 0, 1 : size - 1, c : c + 2] = 1.0
        else:
            images[i, 0, r : r + 5, c : c + 5] = 1.0
    images += noise * torch.randn(images.shape, generator=g)
    return images.clamp(0, 1), labels


def sine_wave(
    frequency: float = 440.0, seconds: float = 0.5, sample_rate: int = 8000, harmonics: int = 1
) -> torch.Tensor:
    """A mono waveform of shape (1, samples): a tone plus optional overtones."""
    t = torch.arange(int(seconds * sample_rate)) / sample_rate
    wave = sum(torch.sin(2 * math.pi * frequency * (k + 1) * t) / (k + 1) for k in range(harmonics))
    return (wave / wave.abs().max()).unsqueeze(0)


def moving_square_video(frames: int = 24, size: int = 64) -> torch.Tensor:
    """A uint8 video of shape (frames, 3, size, size): a square crossing a gradient."""
    ramp = torch.linspace(0, 255, size).round().to(torch.uint8)
    video = torch.zeros(frames, 3, size, size, dtype=torch.uint8)
    video[:, 2] = ramp.view(1, 1, size)  # blue gradient left to right
    side = size // 4
    for f in range(frames):
        x = int((size - side) * f / max(frames - 1, 1))
        video[f, 0, size // 2 - side // 2 : size // 2 + side // 2, x : x + side] = 255
    return video


STABILITIES = ("stable", "beta", "prototype", "alpha", "experimental", "maintenance")


_TOPIC_ID = re.compile(r"^[a-z]+/\d\d$")


@dataclass(frozen=True)
class Api:
    """One public API a topic demonstrates.

    `name` is the fully qualified name as the docs spell it, e.g. "torch.arange".
    `stability` is the label the official docs give it (see docs/coverage.md).
    """

    name: str
    stability: str = "stable"
    url: str | None = None  # filled from doc_links.json when left empty

    def __post_init__(self) -> None:
        if self.stability not in STABILITIES:
            raise ValueError(f"{self.name}: unknown stability {self.stability!r}")

    @property
    def link(self) -> str:
        """Best documentation link we know for this API."""
        return self.url or doc_links().get(self.name) or _search_url(self.name)


@dataclass(frozen=True)
class Topic:
    """Metadata of one topic module."""

    id: str  # "core/01" or "torchvision/03"
    title: str
    summary: str
    apis: tuple[Api, ...]
    # Capabilities (see env.py) the whole topic needs. Individual demos can
    # require more; a topic-level requirement skips every demo at once.
    requires: tuple[str, ...] = ()
    docs: tuple[str, ...] = ()  # extra reading: user guides, tutorials

    def __post_init__(self) -> None:
        if not _TOPIC_ID.match(self.id):
            raise ValueError(f"topic id {self.id!r} must look like 'core/01'")

    @property
    def group(self) -> str:
        return self.id.split("/")[0]

    @property
    def number(self) -> int:
        return int(self.id.split("/")[1])


@cache
def doc_links() -> dict[str, str]:
    """API name -> official docs URL, generated by tools/audit_api.py from the
    libraries' Sphinx inventories. Shipped as data so the app works offline."""
    try:
        text = resources.files("torch_tour").joinpath("doc_links.json").read_text("utf-8")
    except FileNotFoundError:
        return {}
    return json.loads(text)


def _search_url(name: str) -> str:
    # Fallback for names without an inventory entry: the docs site search.
    return f"https://docs.pytorch.org/docs/stable/search.html?q={name}"


# Categorical colors chosen to stay distinguishable for common color-vision
# deficiencies (Okabe-Ito), and readable on light and dark notebook themes.
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#999999"]


def new_figure(width: float = 6.0, height: float = 3.6) -> Figure:
    # Figure() instead of plt.figure(): no global registry, so nothing leaks
    # between reactive re-runs and no GUI backend is ever needed.
    return Figure(figsize=(width, height), layout="constrained")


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


_WRITER = "torch.utils.tensorboard.writer.SummaryWriter"


_WRITER_METHODS = (
    "add_scalar",
    "add_scalars",
    "add_histogram",
    "add_image",
    "add_images",
    "add_figure",
    "add_video",
    "add_audio",
    "add_text",
    "add_graph",
    "add_embedding",
    "add_pr_curve",
    "add_custom_scalars",
    "add_mesh",
    "add_hparams",
    "flush",
    "close",
)


TOPIC = Topic(
    id="core/28",
    title="Training loop, live curves and TensorBoard",
    summary=(
        "The complete training loop written out by hand and explained line by line, then "
        "run through training.fit with live loss curves, a decision boundary that moves "
        "while the model learns, overfitting made visible, checkpoint and resume, and every "
        "SummaryWriter method of torch.utils.tensorboard."
    ),
    apis=(
        Api("torch.nn.Module.train"),
        Api("torch.nn.Module.eval"),
        Api("torch.no_grad"),
        Api("torch.inference_mode"),
        Api("torch.Tensor.backward"),
        Api("torch.nn.utils.clip_grad_norm_"),
        Api("torch.save"),
        Api("torch.load"),
        Api("torch.nn.Module.state_dict"),
        Api("torch.nn.Module.load_state_dict"),
        Api("torch.Generator.get_state"),
        Api("torch.Generator.set_state"),
        Api(_WRITER),
        *(Api(f"{_WRITER}.{name}") for name in _WRITER_METHODS),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/tensorboard.html",
        "https://docs.pytorch.org/docs/2.15/notes/serialization.html",
        "https://docs.pytorch.org/docs/2.15/notes/randomness.html",
    ),
)


@dataclass
class Problem:
    """A 2-D classification task, split into train and validation, plus a plot grid."""

    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    classes: int
    # Axes of the grid on which a decision boundary is evaluated.
    grid_x: torch.Tensor
    grid_y: torch.Tensor

    @property
    def grid(self) -> torch.Tensor:
        """All grid points as rows, ordered so that reshape(len(grid_y), len(grid_x)) works."""
        gx, gy = torch.meshgrid(self.grid_x, self.grid_y, indexing="xy")
        return torch.stack([gx.flatten(), gy.flatten()], dim=1)


def make_problem(
    dataset: str = "moons",
    n: int = 400,
    noise: float = 0.2,
    val_fraction: float = 0.25,
    seed: int = 0,
    resolution: int = 60,
) -> Problem:
    """Build one of the synthetic datasets and hold part of it back for validation."""
    if dataset == "moons":
        x, y = moons(n, noise=noise, seed=seed)
    elif dataset == "spirals":
        x, y = spirals(n, noise=noise, seed=seed)
    elif dataset == "blobs":
        x, y = blobs(n, spread=0.4 + 2 * noise, seed=seed)
    else:
        raise ValueError(f"unknown dataset {dataset!r}; choose moons, spirals or blobs")
    # The generators return the classes one after the other, so the split has
    # to be random: cutting off the tail would remove one class from training.
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))
    n_val = max(int(len(x) * val_fraction), 1)
    val, train = order[:n_val], order[n_val:]
    lo, hi = x.min(dim=0).values - 0.5, x.max(dim=0).values + 0.5
    return Problem(
        x_train=x[train],
        y_train=y[train],
        x_val=x[val],
        y_val=y[val],
        classes=int(y.max()) + 1,
        grid_x=torch.linspace(float(lo[0]), float(hi[0]), resolution),
        grid_y=torch.linspace(float(lo[1]), float(hi[1]), resolution),
    )


def make_mlp(width: int = 32, depth: int = 2, classes: int = 2, seed: int = 0) -> nn.Sequential:
    """`depth` hidden layers of `width` units; the seed fixes the initial weights."""
    torch.manual_seed(seed)
    layers: list[nn.Module] = []
    features = 2
    for _ in range(depth):
        layers += [nn.Linear(features, width), nn.Tanh()]
        features = width
    return nn.Sequential(*layers, nn.Linear(features, classes))


def video_support() -> str:
    """Why `add_video` cannot run here, or an empty string when it can."""
    # SummaryWriter.add_video encodes the frames as a GIF with moviepy.editor.
    # Without it the method prints a message and logs nothing.
    if importlib.util.find_spec("moviepy") is None:
        return "add_video encodes a GIF with the moviepy package, which is not installed."
    if importlib.util.find_spec("moviepy.editor") is None:
        return "add_video needs moviepy.editor, which moviepy 2 no longer ships."
    return ""


def read_tags(log_dir: Path) -> dict[str, list[str]]:
    """What TensorBoard will find in one run directory, read back from its event files."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    # size_guidance 0 means "keep everything"; the default keeps a sample.
    accumulator = EventAccumulator(
        str(log_dir), size_guidance={"scalars": 0, "images": 0, "histograms": 0, "tensors": 0}
    )
    accumulator.Reload()
    tags = accumulator.Tags()
    found = {kind: sorted(names) for kind, names in tags.items() if isinstance(names, list)}
    found["graph"] = ["model graph"] if tags.get("graph") else []
    return {kind: names for kind, names in found.items() if names}


def tensorboard_tour(run: str | None = None) -> dict[str, Any]:
    """Write one of everything TensorBoard can show, and report what landed on disk.

    The run goes to `runs/core-28/<run>` (a timestamp by default). Start the
    viewer with `uv run tensorboard --logdir runs`.
    """
    g = torch.Generator().manual_seed(0)
    writer = make_writer(TOPIC.id, run=run)
    log_dir = Path(writer.log_dir)
    calls: list[dict[str, str]] = []
    skipped: dict[str, str] = {}

    def note(method: str, tag: str, tab: str) -> None:
        calls.append({"method": method, "tag": tag, "TensorBoard tab": tab})

    problem = make_problem("moons", n=200)
    model = make_mlp(16, 2, problem.classes)
    try:
        # --- numbers over time ---
        for step in range(1, 21):
            loss = 1.0 / step
            # One curve per tag; a "/" in the tag groups charts into sections.
            writer.add_scalar("loss/train", loss, global_step=step)
            # Several curves in one chart. Each curve becomes its own sub-run
            # folder, which is why extra event files appear on disk.
            writer.add_scalars("loss_comparison", {"train": loss, "val": loss + 0.1}, step)
            # The distribution of a tensor's values, here a weight matrix.
            writer.add_histogram("weights/first_layer", model[0].weight + 0.01 * step, step)
        note("add_scalar", "loss/train", "Scalars")
        note("add_scalars", "loss_comparison", "Scalars (runs loss_comparison_train / _val)")
        note("add_histogram", "weights/first_layer", "Histograms, Distributions")

        # --- pictures ---
        images, _labels = shapes_images(16, seed=0)
        writer.add_image("shapes/first", images[0], global_step=0)  # (C, H, W)
        writer.add_images("shapes/batch", images, global_step=0)  # (N, C, H, W)
        note("add_image", "shapes/first", "Images")
        note("add_images", "shapes/batch", "Images")
        # A matplotlib figure is rendered to an image. Built with Figure(), not
        # pyplot, so nothing is left in pyplot's global registry.
        figure = line_chart({"loss": [1.0 / s for s in range(1, 21)]}, title="a matplotlib figure")
        writer.add_figure("figures/loss", figure, global_step=0)
        note("add_figure", "figures/loss", "Images")

        # --- video and audio ---
        reason = video_support()
        if reason:
            skipped["add_video"] = reason
        else:
            video = moving_square_video(frames=12, size=32)
            # Shape (N, T, C, H, W); uint8 values are taken as 0..255.
            writer.add_video("video/square", video.unsqueeze(0), global_step=0, fps=8)
            note("add_video", "video/square", "Images")
        tone = sine_wave(440.0, seconds=0.5, sample_rate=8000)
        # Shape (1, samples), values in [-1, 1].
        writer.add_audio("audio/tone", tone, global_step=0, sample_rate=8000)
        note("add_audio", "audio/tone", "Audio")

        # --- text ---
        writer.add_text("notes", "Run notes in **markdown**: lr 0.01, seed 0.", global_step=0)
        note("add_text", "notes", "Text")

        # --- the model's structure ---
        with warnings.catch_warnings():
            # add_graph records the model with the TorchScript tracer, which is
            # deprecated and says so; the graph tab has no other source yet.
            warnings.simplefilter("ignore")
            writer.add_graph(model, problem.x_train[:4])
        note("add_graph", "(no tag)", "Graphs")

        # --- high-dimensional points, projected in the browser ---
        with torch.no_grad():
            features = model[:-1](problem.x_train[:100])
        writer.add_embedding(
            features,
            metadata=[f"class {int(label)}" for label in problem.y_train[:100]],
            tag="hidden_features",
            global_step=0,
        )
        note("add_embedding", "hidden_features", "Projector")

        # --- precision-recall curve of a binary classifier ---
        with torch.no_grad():
            probability = model(problem.x_val).softmax(dim=1)[:, 1]
        writer.add_pr_curve("pr/class_1", problem.y_val, probability, global_step=0)
        note("add_pr_curve", "pr/class_1", "PR Curves")

        # --- a custom dashboard that combines existing scalar tags ---
        writer.add_custom_scalars(
            {"Overview": {"losses": ["Multiline", ["loss/train", "loss_comparison"]]}}
        )
        note("add_custom_scalars", "(layout)", "Custom Scalars")

        # --- 3-D geometry: a tetrahedron ---
        vertices = torch.tensor([[[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]])
        faces = torch.tensor([[[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]])
        colors = torch.randint(0, 256, (1, 4, 3), generator=g)
        writer.add_mesh("mesh/tetrahedron", vertices, colors=colors, faces=faces, global_step=0)
        note("add_mesh", "mesh/tetrahedron", "Mesh")

        # --- hyperparameters and the metric they led to, for comparing runs ---
        writer.add_hparams(
            {"lr": 0.01, "optimizer": "adam", "width": 16},
            {"hparam/accuracy": 0.9, "hparam/loss": 0.05},
            run_name="hparams",
        )
        note("add_hparams", "hparam/accuracy, hparam/loss", "HParams (sub-run hparams)")

        # flush() forces buffered events to disk now (a live TensorBoard then
        # shows them); close() flushes and releases the files.
        writer.flush()
        note("flush", "", "")
    finally:
        writer.close()
    note("close", "", "")

    event_files = sorted(
        str(p.relative_to(log_dir)) for p in log_dir.rglob("events.out.tfevents.*")
    )
    sub_runs = sorted({str(Path(name).parent) for name in event_files} - {"."})
    return {
        "log_dir": str(log_dir),
        "event files": event_files,
        "other files": sorted(
            str(p.relative_to(log_dir))
            for p in log_dir.rglob("*")
            if p.is_file() and "tfevents" not in p.name
        ),
        "tags": read_tags(log_dir),
        "tags in sub-runs": {name: read_tags(log_dir / name) for name in sub_runs},
        "calls": calls,
        "skipped": skipped,
        "command": f"uv run tensorboard --logdir {runs_root().name}",
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(tensorboard_tour())
