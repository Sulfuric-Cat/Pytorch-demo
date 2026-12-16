"""torchvision/10 · Feature extraction.

Intermediate activations are what detection backbones, perceptual losses and
visualisations need. `create_feature_extractor` traces a model with torch.fx
and returns a new module whose output is a dict of the nodes you asked for,
including results of plain functions (a residual addition, a flatten) that a
forward hook on a module cannot reach. This topic lists the node names, extracts
feature maps from a ResNet-18 with random weights, and compares with hooks.

Docs: https://docs.pytorch.org/vision/stable/feature_extraction.html
"""

from __future__ import annotations

import warnings
from typing import Any

import torch

from torch_tour.ecosystem.torchvision.t01_transforms import scene, seeded
from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

models = optional_import("torchvision.models")
feature_extraction = optional_import("torchvision.models.feature_extraction")

_FE = "torchvision.models.feature_extraction"

TOPIC = Topic(
    id="torchvision/10",
    title="Feature extraction",
    summary=(
        "get_graph_node_names in train and eval mode, create_feature_extractor on a "
        "ResNet-18 with random weights returning a dict of feature maps (module outputs and "
        "function results such as a residual addition), and the same features collected "
        "with forward hooks for comparison."
    ),
    requires=("lib:torchvision",),
    apis=(
        Api(f"{_FE}.get_graph_node_names"),
        Api(f"{_FE}.create_feature_extractor"),
        Api("torchvision.models.resnet18"),
        Api("torchvision.models.get_model"),
        Api("torch.nn.Module.register_forward_hook"),
        Api("torch.fx.GraphModule"),
    ),
    docs=(
        "https://docs.pytorch.org/vision/stable/feature_extraction.html",
        "https://docs.pytorch.org/docs/stable/fx.html",
    ),
)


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


@demo("Graph node names")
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


def _resnet_nodes() -> dict[str, str]:
    """Node -> output key. Includes a function result ("layer1.0.add") on purpose."""
    return {
        "x": "input",
        "relu": "stem",
        "layer1.0.add": "first residual sum",
        "layer1": "layer1",
        "layer2": "layer2",
        "layer3": "layer3",
        "layer4": "layer4",
        "flatten": "pooled vector",
    }


@demo("create_feature_extractor on a ResNet-18")
def extract_features(nodes: tuple[str, ...] = ("relu", "layer1", "layer2", "layer3", "layer4")):
    """Ask for named nodes and get a dict of their outputs from one forward pass.

    `return_nodes` maps node names to the keys of the output dict. The new
    module is a `torch.fx.GraphModule` that contains only the part of the graph
    those nodes need: nothing after the last requested node is computed.
    """
    net = _model("resnet18")
    names = _resnet_nodes()
    extractor = feature_extraction.create_feature_extractor(
        net, return_nodes={n: names[n] for n in nodes}
    )
    x = (scene(128)["image"].float() / 255).unsqueeze(0)
    with torch.inference_mode():
        features = extractor(x)
    # Averaging over channels gives one picture per map; 512 channels of layer4
    # would not fit on a screen.
    maps = {k: v[0].mean(0) for k, v in features.items() if v.ndim == 4}
    return {
        "shapes": {k: tuple(v.shape) for k, v in features.items()},
        "channel-mean maps": maps,
        "extractor is a torch.fx.GraphModule": isinstance(extractor, torch.fx.GraphModule),
        "submodules kept": sorted(name for name, _ in extractor.named_children()),
        "fc is dropped (not needed)": not hasattr(extractor, "fc"),
    }


@demo("Forward hooks versus the extractor")
def hooks_vs_extractor() -> dict[str, Any]:
    """Collect the same activations with forward hooks and compare.

    A hook fires when a module's forward returns, so it can capture `layer1`
    or `relu` but not the `+` inside a residual block or the `torch.flatten`
    call in ResNet.forward: those are functions, not modules. Hooks also need
    explicit removal; the extractor is a separate module and leaves the model
    untouched.
    """
    net = _model("resnet18")
    captured: dict[str, torch.Tensor] = {}
    handles = [
        getattr(net, name).register_forward_hook(
            lambda _m, _inp, out, name=name: captured.__setitem__(name, out)
        )
        for name in ("relu", "layer1", "layer4")
    ]
    x = (scene(96)["image"].float() / 255).unsqueeze(0)
    try:
        with torch.inference_mode():
            net(x)
    finally:
        # Hooks stay registered until removed; leaking them slows every later call.
        for h in handles:
            h.remove()
    extractor = feature_extraction.create_feature_extractor(
        net, return_nodes=["relu", "layer1", "layer4", "layer1.0.add", "flatten"]
    )
    with torch.inference_mode():
        fx_out = extractor(x)
    same = {k: bool(torch.equal(captured[k], fx_out[k])) for k in captured}
    return {
        "hook outputs equal extractor outputs": same,
        "only reachable through the extractor": {
            k: tuple(fx_out[k].shape) for k in ("layer1.0.add", "flatten")
        },
        "hooks left on the model after removal": len(net._forward_hooks)
        + len(net.layer1._forward_hooks),
        "generated forward (first lines)": "\n".join(extractor.code.strip().splitlines()[:12]),
    }
