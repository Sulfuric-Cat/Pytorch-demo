"""Pruning methods and what they store

From torch-tour core/25, Initialization, parametrization and pruning. Runs on its own; needs torch.

Generated from src/torch_tour/core/t25_init_parametrize.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.nn.utils import prune


class ThresholdPruning(prune.BasePruningMethod):
    """Custom pruning: remove every weight whose magnitude is below a threshold."""

    PRUNING_TYPE = "unstructured"

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold

    def compute_mask(self, t: torch.Tensor, default_mask: torch.Tensor) -> torch.Tensor:
        # Combine with the existing mask so that pruned weights stay pruned.
        return default_mask * (t.abs() > self.threshold)


def _masks(amount: float) -> dict[str, Any]:
    """Apply each pruning function to a fresh copy of one layer and collect the masks."""
    torch.manual_seed(0)
    base = nn.Linear(12, 8)
    checker = (torch.arange(8).view(-1, 1) + torch.arange(12)) % 2
    methods: dict[str, Callable[[nn.Module], Any]] = {
        "identity": lambda m: prune.identity(m, "weight"),
        "random_unstructured": lambda m: prune.random_unstructured(m, "weight", amount=amount),
        "l1_unstructured": lambda m: prune.l1_unstructured(m, "weight", amount=amount),
        # Structured: whole rows (dim=0, output neurons) at once.
        "random_structured (rows)": lambda m: prune.random_structured(
            m, "weight", amount=amount, dim=0
        ),
        "ln_structured (n=2, rows)": lambda m: prune.ln_structured(
            m, "weight", amount=amount, n=2, dim=0
        ),
        "ln_structured (n=1, columns)": lambda m: prune.ln_structured(
            m, "weight", amount=amount, n=1, dim=1
        ),
        "custom_from_mask (checkerboard)": lambda m: prune.custom_from_mask(
            m, "weight", mask=checker
        ),
        "ThresholdPruning (|w| > 0.15)": lambda m: ThresholdPruning.apply(
            m, "weight", threshold=0.15
        ),
    }
    masks, kinds = {}, {}
    for name, fn in methods.items():
        layer = copy.deepcopy(base)
        fn(layer)
        masks[name] = layer.weight_mask.clone()
        hook = next(iter(layer._forward_pre_hooks.values()))
        kinds[name] = type(hook).__name__
    return {"masks": masks, "base": base, "method classes": kinds}


def pruning_methods(amount: float = 0.5) -> dict[str, Any]:
    """Every pruning function on the same Linear(12, 8) weight, and the mechanics behind them.

    Pruning does not shrink anything: it renames the parameter to
    `weight_orig`, adds a buffer `weight_mask`, and installs a forward pre-hook
    that recomputes `weight = weight_orig * weight_mask` before each call.
    `prune.remove` makes it permanent by baking the product into a plain
    parameter. Structured methods remove whole rows or columns, which is what
    can actually be cut out of the matrix to save compute.
    """
    collected = _masks(amount)
    base = copy.deepcopy(collected["base"])
    prune.l1_unstructured(base, "weight", amount=amount)
    names_after = (
        [n for n, _ in base.named_parameters()],
        [n for n, _ in base.named_buffers()],
    )
    product = torch.equal(base.weight, base.weight_orig * base.weight_mask)
    # Pruning twice: the second amount applies to what is still unpruned, and
    # the methods are kept together in a PruningContainer.
    prune.random_unstructured(base, "weight", amount=0.5)
    container = next(iter(base._forward_pre_hooks.values()))
    remaining = float(base.weight_mask.mean())
    pruned_flag = prune.is_pruned(base)
    prune.remove(base, "weight")
    # global_unstructured ranks weights of several layers together.
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(12, 8), nn.Linear(8, 8), nn.Linear(8, 4))
    with torch.no_grad():
        net[1].weight.mul_(10)  # make one layer's weights much larger
    prune.global_unstructured(
        [(m, "weight") for m in net], pruning_method=prune.L1Unstructured, amount=0.5
    )
    return {
        "masks": collected["masks"],
        "facts": {
            "hook class per method": collected["method classes"],
            "parameters / buffers after pruning": names_after,
            "weight == weight_orig * weight_mask": product,
            "after a second prune: hook type": type(container).__name__,
            "is a PruningContainer": isinstance(container, prune.PruningContainer),
            "methods in the container": [type(m).__name__ for m in container._pruning_methods],
            f"fraction kept after {amount} then 0.5": round(remaining, 3),
            "is_pruned before remove": pruned_flag,
            "after remove: parameters": [n for n, _ in base.named_parameters()],
            "is_pruned after remove": prune.is_pruned(base),
            "global_unstructured(0.5): fraction kept per layer": [
                round(float(m.weight_mask.mean()), 3) for m in net
            ],
            # Class-based API, used by global_unstructured and for custom methods.
            "classes": [
                c.__name__
                for c in (
                    prune.Identity,
                    prune.RandomUnstructured,
                    prune.L1Unstructured,
                    prune.RandomStructured,
                    prune.LnStructured,
                    prune.CustomFromMask,
                )
            ],
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(pruning_methods())
