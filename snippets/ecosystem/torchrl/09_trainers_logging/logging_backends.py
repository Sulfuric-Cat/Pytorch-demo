"""Loggers: CSV and TensorBoard

From torch-tour torchrl/09, Trainers, loggers, recorders and checkpoints. Runs on its own; needs torch, torchrl.

Generated from src/torch_tour/ecosystem/torchrl/t09_trainers_logging.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import csv
import os
import tempfile
from pathlib import Path
from typing import Any

import torch
import torchrl.record.loggers as loggers


def runs_root() -> Path:
    """Folder that holds all TensorBoard runs (override with TORCH_TOUR_RUNS)."""
    return Path(os.environ.get("TORCH_TOUR_RUNS", "runs")).resolve()


def _close_csv_files(logger: Any) -> None:
    """CSVLogger keeps one open file per scalar and closes them only when it is
    garbage collected. Windows cannot delete an open file, so close them before
    the temporary folder is removed."""
    for handle in logger.experiment.files.values():
        handle.close()


def _read_csv_scalars(folder: Path) -> dict[str, list[tuple[float, float]]]:
    """CSVLogger writes one file per scalar: rows of `step,value`."""
    out = {}
    for path in sorted(folder.rglob("scalars/*.csv")):
        with path.open() as f:
            out[path.stem] = [(float(step), float(value)) for step, value in csv.reader(f)]
    return out


def logging_backends(steps: int = 20, seed: int = 0) -> dict[str, Any]:
    """The same scalars through two Logger backends.

    `generate_exp_name` makes a unique, sortable run name; `get_logger` builds
    any backend from its name, which is how config files choose one. The CSV
    logger goes to a temporary folder; the TensorBoard run goes to the
    project's runs folder so `tensorboard --logdir runs` shows it.
    """
    g = torch.Generator().manual_seed(seed)
    name = loggers.generate_exp_name("demo", "logging")
    values = torch.randn(steps, generator=g).cumsum(0)
    with tempfile.TemporaryDirectory() as folder:
        csv_logger = loggers.get_logger("csv", logger_name=folder, experiment_name=name)
        board = loggers.get_logger(
            "tensorboard", logger_name=str(runs_root() / "torchrl-09"), experiment_name=name
        )
        for step, value in enumerate(values.tolist()):
            # One call per backend: training code talks to the Logger
            # interface and does not care where the numbers end up.
            for logger in (csv_logger, board):
                logger.log_scalar("random_walk", value, step=step)
        csv_logger.log_hparams({"lr": 1e-3, "gamma": 0.99})
        board.experiment.flush()
        _close_csv_files(csv_logger)
        csv_files = sorted(
            p.relative_to(folder).as_posix() for p in Path(folder).rglob("*") if p.is_file()
        )
        read_back = _read_csv_scalars(Path(folder))["random_walk"]
    return {
        "experiment name": name,
        "get_logger('csv') type": type(csv_logger).__name__,
        "get_logger('tensorboard') type": type(board).__name__,
        "TensorboardLogger instance": isinstance(board, loggers.TensorboardLogger),
        "both are Logger": all(isinstance(lg, loggers.Logger) for lg in (csv_logger, board)),
        "CSV files": csv_files,
        "CSV rows read back": len(read_back),
        "values": values,
        "TensorBoard log dir": str(board.log_dir),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(logging_backends())
