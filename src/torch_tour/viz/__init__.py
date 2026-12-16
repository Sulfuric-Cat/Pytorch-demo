"""Turn demo results into figures and diagrams.

Everything here returns plain objects (a matplotlib `Figure`, or mermaid text),
never touches global pyplot state and never imports marimo. That keeps the
functions usable in tests and safe when several notebooks render at once.

`viz.common` holds the helpers many topics share; they are re-exported here, so
`viz.line_chart(...)` works. Figures that belong to one area live in that area's
module, e.g. `viz.autograd` or `viz.training`.
"""

from torch_tour.viz import (
    autograd,
    compiler,
    distributed,
    eco_ao,
    eco_interpret,
    eco_media,
    eco_rec,
    eco_rl,
    eco_tensordict,
    eco_vision,
    nn,
    numerics,
    perf,
    tensors,
    training,
)
from torch_tour.viz.common import (
    PALETTE,
    autograd_mermaid,
    bar_chart,
    category_matrix,
    decision_boundary,
    heatmap_grid,
    image_grid,
    line_chart,
    new_figure,
    tensor_heatmap,
    to_numpy,
)

__all__ = [
    "PALETTE",
    "autograd",
    "autograd_mermaid",
    "bar_chart",
    "category_matrix",
    "compiler",
    "decision_boundary",
    "distributed",
    "eco_ao",
    "eco_interpret",
    "eco_media",
    "eco_rec",
    "eco_rl",
    "eco_tensordict",
    "eco_vision",
    "heatmap_grid",
    "image_grid",
    "line_chart",
    "new_figure",
    "nn",
    "numerics",
    "perf",
    "tensor_heatmap",
    "tensors",
    "to_numpy",
    "training",
]
