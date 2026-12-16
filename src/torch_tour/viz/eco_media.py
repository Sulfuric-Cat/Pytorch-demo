"""Figures for the torchcodec and torchaudio topics.

Same rules as `viz.common`: take plain data (tensors, numbers, lists), return a
matplotlib `Figure` (from `new_figure`) or diagram text. Never import marimo or the
ecosystem library itself here, so `torch_tour.viz` imports without the extras.
"""

from __future__ import annotations

from torch_tour.viz.common import PALETTE, new_figure, to_numpy

__all__: list[str] = []
_ = (PALETTE, new_figure, to_numpy)  # shared building blocks for the functions added below
