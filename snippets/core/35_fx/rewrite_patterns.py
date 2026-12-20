"""Pattern rewriting with replace_pattern

From torch-tour core/35, torch.fx. Runs on its own; needs torch.

Generated from src/torch_tour/core/t35_fx.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.fx as fx
from torch import nn
from torch.fx.passes.shape_prop import ShapeProp
from torch.fx.subgraph_rewriter import replace_pattern_with_filters


def _target(target: Any) -> str:
    """A short readable name for a node target."""
    if isinstance(target, str):
        return target
    text = str(target)
    if text.startswith("<"):  # builtins print as "<built-in function add>"
        return getattr(target, "__name__", text)
    return text


def _calls(graph: fx.Graph) -> list[str]:
    return [_target(node.target) for node in graph.nodes if node.op.startswith("call")]


def _relu_plus_clamp(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x) + x.clamp(min=0)


def _double_relu(x: torch.Tensor) -> torch.Tensor:
    return 2 * torch.relu(x)


def rewrite_patterns(only_wide: bool = False) -> dict[str, Any]:
    """Find a subgraph by example and replace it, optionally only where a filter agrees."""
    torch.manual_seed(0)

    class TwoSites(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.narrow = nn.Linear(4, 4)
            self.wide = nn.Linear(4, 16)

        def forward(self, x):
            a = self.narrow(x)
            a = torch.relu(a) + a.clamp(min=0)
            b = self.wide(a)
            return torch.relu(b) + b.clamp(min=0)

    model = TwoSites()
    x = torch.randn(3, 4)
    gm = fx.symbolic_trace(model)
    before = _calls(gm.graph)

    if only_wide:
        # Shapes are not part of a traced graph until a pass records them.
        ShapeProp(gm).propagate(x)

        def is_wide(match: Any, original: fx.Graph, pattern: fx.Graph) -> bool:
            # nodes_map maps pattern nodes to the nodes they matched.
            (placeholder,) = [n for n in match.nodes_map if n.op == "placeholder"]
            return match.nodes_map[placeholder].meta["tensor_meta"].shape[-1] > 8

        matches = replace_pattern_with_filters(
            gm, _relu_plus_clamp, _double_relu, match_filters=[is_wide]
        )
    else:
        # The pattern and the replacement are themselves traced functions. For
        # non-negative values relu(x) + clamp(x, 0) is exactly 2 * relu(x).
        matches = fx.replace_pattern(gm, _relu_plus_clamp, _double_relu)
    return {
        "matches replaced": len(matches),
        "calls before": before,
        "calls after": _calls(gm.graph),
        "code after": gm.code.strip(),
        "result unchanged": torch.allclose(gm(x), model(x)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(rewrite_patterns())
