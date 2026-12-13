"""TensorBoard logging for training topics, via torch.utils.tensorboard.

Every training demo accepts an optional `writer`. The notebooks create one with
`make_writer`, so all runs land under one folder and can be compared with::

    uv run tensorboard --logdir runs
"""

from __future__ import annotations

import os
import time
from pathlib import Path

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
