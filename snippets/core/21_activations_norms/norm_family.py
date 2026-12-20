"""All normalization classes and their functional forms

From torch-tour core/21, Activations, normalization, dropout and linear layers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t21_activations_norms.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def norm_family(seed: int = 0) -> list[dict[str, Any]]:
    """Every normalization class once, compared with its `nn.functional` twin.

    The functional forms take the statistics and weights as arguments, which is
    what `torch.func.functional_call` and hand-written layers build on.
    """
    g = torch.Generator().manual_seed(seed)
    rand = lambda *shape: torch.randn(*shape, generator=g)  # noqa: E731
    x1, x2, x3 = rand(4, 6, 5), rand(4, 6, 5, 5), rand(4, 6, 3, 3, 3)
    rows: list[dict[str, Any]] = []

    def add(layer: nn.Module, x: torch.Tensor, functional: Any, name: str, note: str = "") -> None:
        # Read the class name first: a lazy layer changes its class on the first call.
        label = type(layer).__name__
        y = layer(x)
        rows.append(
            {
                "layer": label,
                "input": tuple(x.shape),
                "parameters": sum(p.numel() for p in layer.parameters()),
                "buffers": [n for n, _ in layer.named_buffers()],
                "functional": name,
                "functional == module": bool(torch.allclose(functional(x), y, atol=1e-5)),
                "note": note,
            }
        )

    # Batch statistics: training=True with no running buffers reproduces a
    # freshly built layer in training mode.
    batch = lambda x: F.batch_norm(x, None, None, training=True)  # noqa: E731
    add(nn.BatchNorm1d(6), x1, batch, "F.batch_norm", "input (N, C) or (N, C, L)")
    add(nn.BatchNorm2d(6), x2, batch, "F.batch_norm", "input (N, C, H, W)")
    add(nn.BatchNorm3d(6), x3, batch, "F.batch_norm", "input (N, C, D, H, W)")
    lazy_note = "num_features inferred from the first input"
    add(nn.LazyBatchNorm1d(), x1, batch, "F.batch_norm", lazy_note)
    add(nn.LazyBatchNorm2d(), x2, batch, "F.batch_norm", lazy_note)
    add(nn.LazyBatchNorm3d(), x3, batch, "F.batch_norm", lazy_note)
    # SyncBatchNorm computes the batch statistics across all processes of a
    # distributed run (core/44). In a single process it behaves like BatchNorm.
    add(nn.SyncBatchNorm(6), x2, batch, "F.batch_norm", "cross-process statistics, see core/44")

    inst = lambda x: F.instance_norm(x)  # noqa: E731
    no_affine = "affine=False and no running stats by default"
    add(nn.InstanceNorm1d(6), x1, inst, "F.instance_norm", no_affine)
    add(nn.InstanceNorm2d(6), x2, inst, "F.instance_norm", no_affine)
    add(nn.InstanceNorm3d(6), x3, inst, "F.instance_norm", no_affine)
    # A trap: the lazy classes do not share InstanceNorm's defaults.
    lazy_inst = "lazy; defaults to affine=True, track_running_stats=True (unlike InstanceNorm)"
    add(nn.LazyInstanceNorm1d(), x1, inst, "F.instance_norm", lazy_inst)
    add(nn.LazyInstanceNorm2d(), x2, inst, "F.instance_norm", lazy_inst)
    add(nn.LazyInstanceNorm3d(), x3, inst, "F.instance_norm", lazy_inst)

    add(nn.GroupNorm(3, 6), x2, lambda x: F.group_norm(x, 3), "F.group_norm", "3 groups of 2")
    add(
        nn.LayerNorm(5),
        x1,
        lambda x: F.layer_norm(x, [5]),
        "F.layer_norm",
        "normalizes the LAST dimensions given by normalized_shape",
    )
    add(
        nn.RMSNorm(5),
        x1,
        lambda x: F.rms_norm(x, [5]),
        "F.rms_norm",
        "divides by the root mean square; no mean subtraction, no bias",
    )
    add(
        nn.LocalResponseNorm(3),
        x2,
        lambda x: F.local_response_norm(x, 3),
        "F.local_response_norm",
        "divides by activity of neighbouring channels (AlexNet)",
    )

    # convert_sync_batchnorm swaps every BatchNorm in a model for SyncBatchNorm
    # and keeps weights and statistics; it is the one-line DDP preparation step.
    model = nn.Sequential(nn.Conv2d(6, 6, 1), nn.BatchNorm2d(6), nn.ReLU())
    converted = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    rows.append(
        {
            "layer": "SyncBatchNorm.convert_sync_batchnorm(model)",
            "input": "a model with BatchNorm2d",
            "parameters": sum(p.numel() for p in converted.parameters()),
            "buffers": [n for n, _ in converted[1].named_buffers()],
            "functional": "",
            "functional == module": "",
            "note": f"layer 1 became {type(converted[1]).__name__}",
        }
    )
    # F.normalize is not a layer with statistics: it rescales vectors to unit length.
    v = rand(4, 6)
    unit = F.normalize(v, p=2.0, dim=1)
    rows.append(
        {
            "layer": "(no class)",
            "input": tuple(v.shape),
            "parameters": 0,
            "buffers": [],
            "functional": "F.normalize",
            "functional == module": bool(torch.allclose(unit.norm(dim=1), torch.ones(4))),
            "note": "unit L2 norm along dim; the check is that row norms are 1",
        }
    )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(norm_family())
