"""Graph node names

From torch-tour torchvision/10, Feature extraction. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t10_feature_extraction.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Iterator
from typing import Any

import torch
import torchvision.models as models
import torchvision.models.feature_extraction as feature_extraction


@contextlib.contextmanager
def seeded(seed: int) -> Iterator[None]:
    """Seed torch's global generator for a block, then restore it.

    v2 transforms draw their random parameters from the global generator and
    take no `generator` argument. `fork_rng` saves and restores its state, so a
    demo is reproducible without changing randomness for anything else.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        yield


class TrainOnlyNoise(torch.nn.Module):
    """A toy model whose forward branches on `self.training`, like many real ones."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, 3)
        self.head = torch.nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        if self.training:
            # Feature noise as augmentation: this node exists only in training.
            h = h + 0.1 * torch.randn_like(h)
        return self.head(h.mean(dim=(2, 3)))


def _model(name: str) -> torch.nn.Module:
    # Random weights: node names and shapes do not depend on training.
    with seeded(0):
        if name == "toy (training-only branch)":
            return TrainOnlyNoise().eval()
        return models.get_model(name, weights=None).eval()


def graph_node_names(model: str = "resnet18", tail: int = 12) -> dict[str, Any]:
    """`get_graph_node_names` traces the model twice and lists every node name.

    The names are module paths ("layer1.0.conv1") for module calls and
    "<path>.<function>" ("layer1.0.add") for function calls inside a module's
    forward. Train and eval graphs differ when forward branches on
    `self.training` (try the toy model), so the function returns both lists;
    for the torchvision classifiers shown here they are identical.
    """
    # When the graphs differ the function warns; the warning is returned as data.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        train_nodes, eval_nodes = feature_extraction.get_graph_node_names(_model(model))
    only_train = [n for n in train_nodes if n not in eval_nodes]
    only_eval = [n for n in eval_nodes if n not in train_nodes]
    functional = [n for n in eval_nodes if n.split(".")[-1] in {"add", "flatten", "mul", "cat"}]
    return {
        "nodes (train, eval)": (len(train_nodes), len(eval_nodes)),
        "first nodes": eval_nodes[:8],
        "last nodes": eval_nodes[-tail:],
        "only in train": only_train,
        "only in eval": only_eval,
        "function-call nodes (add, mul, flatten, cat)": functional[:12],
        "warning": " ".join(str(w.message) for w in caught) or None,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(graph_node_names())
