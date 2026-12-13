"""Figures for core/07 to core/13: random numbers, distributions, complex, sparse, masked, foreach, serialization.

Same rules as `viz.common`: take plain data, return a matplotlib `Figure` (from
`new_figure`) or diagram text, never import marimo, never use pyplot state.
"""

from __future__ import annotations

from torch_tour.viz.common import PALETTE, new_figure, to_numpy

__all__: list[str] = []
_ = (PALETTE, new_figure, to_numpy)  # shared building blocks for the functions added below
