"""Operator tags

From torch-tour core/38, Custom operators and `__torch_function__`. Runs on its own; needs torch.

Generated from src/torch_tour/core/t38_custom_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import itertools
import os
from typing import Any

import torch
from torch import Tensor

# Operators live in one process-wide registry and cannot be redefined. Every
# demo run therefore uses a fresh namespace, so running a notebook cell twice
# defines new operators instead of failing with "already registered".
_RUN = itertools.count()


def _namespace(tag: str) -> str:
    return f"tour_{tag}_{os.getpid()}_{next(_RUN)}"


def operator_tags() -> dict[str, Any]:
    """torch.Tag labels that compilers read from an operator's OpOverload."""
    aten = torch.ops.aten
    examples = {
        "aten.add.Tensor": aten.add.Tensor,
        "aten.add_.Tensor": aten.add_.Tensor,
        "aten.sin.out": aten.sin.out,
        "aten.view.default": aten.view.default,
        "aten.nonzero.default": aten.nonzero.default,
        "aten.randn.default": aten.randn.default,
        "aten.mm.default": aten.mm.default,
        "aten.sum.default": aten.sum.default,
    }
    rows = [
        {"operator": name, "tags": ", ".join(tag.name for tag in op.tags)}
        for name, op in examples.items()
    ]
    ns = _namespace("tags")

    # custom_op accepts tags too. pt2_compliant_tag is added automatically:
    # custom_op operators are built to work with torch.compile.
    @torch.library.custom_op(f"{ns}::triple", mutates_args=(), tags=(torch.Tag.pointwise,))
    def triple(x: Tensor) -> Tensor:
        return x * 3

    custom = getattr(torch.ops, ns).triple.default
    return {
        "tags of some aten operators": rows,
        "custom_op with tags=(torch.Tag.pointwise,)": [tag.name for tag in custom.tags],
        "every torch.Tag": [tag.name for tag in torch.Tag.__members__.values()],
        "torch.Tag.pointwise in aten.add.Tensor.tags": torch.Tag.pointwise in aten.add.Tensor.tags,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(operator_tags())
