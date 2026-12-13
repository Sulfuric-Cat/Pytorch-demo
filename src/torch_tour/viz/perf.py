"""Figures for core/39 to core/42 and core/48 to core/50: profiler, benchmarks, devices, multiprocessing, utilities.

Same rules as `viz.common`: take plain data, return a matplotlib `Figure` (from
`new_figure`) or diagram text, never import marimo, never use pyplot state.
"""

from __future__ import annotations

from torch_tour.viz.common import PALETTE, new_figure, to_numpy

__all__: list[str] = []
_ = (PALETTE, new_figure, to_numpy)  # shared building blocks for the functions added below
