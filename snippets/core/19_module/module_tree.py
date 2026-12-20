"""A module tree with parameter counts

From torch-tour core/19, Module anatomy, containers and hooks. Runs on its own; needs torch.

Generated from src/torch_tour/core/t19_module.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import torch
from torch import nn


class Block(nn.Module):
    """Linear + activation, used to build nested models for the traversal demos."""

    def __init__(self, n_in: int, n_out: int) -> None:
        super().__init__()
        self.linear = nn.Linear(n_in, n_out)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.linear(x))


def module_tree(hidden: int = 8, blocks: int = 2) -> list[dict[str, Any]]:
    """One row per module: its path, its parent, and how many parameters it holds.

    The rows are what `viz.nn.module_tree_mermaid` draws. Counting parameters per
    subtree is the quickest way to see where a model's size comes from.
    """
    body = nn.Sequential(*[Block(4 if i == 0 else hidden, hidden) for i in range(blocks)])
    model = nn.Sequential(
        OrderedDict(body=body, norm=nn.BatchNorm1d(hidden), head=nn.Linear(hidden, 2))
    )
    rows = []
    for path, module in model.named_modules():
        own = sum(p.numel() for p in module.parameters(recurse=False))
        rows.append(
            {
                "path": path or "(root)",
                # The parent path is everything before the last dot; top-level
                # modules hang off the root.
                "parent": (path.rpartition(".")[0] or "(root)") if path else "",
                "type": type(module).__name__,
                "own parameters": own,
                "parameters in subtree": sum(p.numel() for p in module.parameters()),
                "buffers": sum(b.numel() for b in module.buffers(recurse=False)),
            }
        )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(module_tree())
