"""Detection layers

From torch-tour torchvision/07, Operators: NMS, RoI, boxes, losses and layers. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t07_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import torch
import torch.nn.functional as nnf
import torchvision.ops as ops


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


def layers() -> dict[str, Any]:
    """The layers in `torchvision.ops`, each on a small input, with a check of its contract."""
    with seeded(0):
        x = torch.rand(2, 8, 16, 16)
        rows = []
        modules = {
            "Conv2dNormActivation(8, 16, 3, stride=2)": ops.Conv2dNormActivation(8, 16, 3, 2),
            "Conv3dNormActivation(8, 16, 3)": ops.Conv3dNormActivation(8, 16, 3),
            "DeformConv2d(8, 16, 3, padding=1)": ops.DeformConv2d(8, 16, 3, padding=1),
            "SqueezeExcitation(8, 2)": ops.SqueezeExcitation(8, 2),
            "FrozenBatchNorm2d(8)": ops.FrozenBatchNorm2d(8),
            "DropBlock2d(p=0.2, block_size=3)": ops.DropBlock2d(0.2, 3),
            "DropBlock3d(p=0.2, block_size=3)": ops.DropBlock3d(0.2, 3),
            "StochasticDepth(p=0.5, 'row')": ops.StochasticDepth(0.5, "row"),
            "MLP(8, [32, 4])": ops.MLP(8, [32, 4]),
            "Permute([0, 2, 3, 1])": ops.Permute([0, 2, 3, 1]),
        }
        for name, m in modules.items():
            if "3d" in name:
                inp = x.unsqueeze(2).expand(2, 8, 4, 16, 16).contiguous()
            elif name.startswith("DeformConv2d"):
                # The offsets (2 per kernel tap per position) come from another
                # conv in a real model; zeros give an ordinary convolution.
                inp = (x, torch.zeros(2, 2 * 9, 16, 16))
            elif name.startswith("MLP"):
                inp = x.mean(dim=(2, 3))
            else:
                inp = x
            out = m(*inp) if isinstance(inp, tuple) else m(inp)
            rows.append(
                {
                    "layer": name,
                    "output shape": str(tuple(out.shape)),
                    "trainable parameters": sum(p.numel() for p in m.parameters()),
                    "buffers": sum(b.numel() for b in m.buffers()),
                }
            )

        deform = modules["DeformConv2d(8, 16, 3, padding=1)"]
        zeros = torch.zeros(2, 18, 16, 16)
        same_as_conv = torch.allclose(
            ops.deform_conv2d(x, zeros, deform.weight, deform.bias, padding=(1, 1)),
            nnf.conv2d(x, deform.weight, deform.bias, padding=1),
            atol=1e-5,
        )
        # A mask (modulated deformable conv, DCNv2) scales each tap; zero kills them all.
        masked = ops.deform_conv2d(
            x, zeros, deform.weight, None, padding=(1, 1), mask=torch.zeros(2, 9, 16, 16)
        )
        se = modules["SqueezeExcitation(8, 2)"]
        scale = se(torch.ones(1, 8, 4, 4))[0, :, 0, 0]
    return {
        "rows": rows,
        "deform_conv2d with zero offsets equals conv2d": bool(same_as_conv),
        "deform_conv2d with a zero mask is all zeros": bool(masked.abs().max() == 0),
        "SqueezeExcitation channel scales (sigmoid, in (0, 1))": [
            round(v, 3) for v in scale.tolist()
        ],
        "FrozenBatchNorm2d has no trainable parameters": not list(
            modules["FrozenBatchNorm2d(8)"].parameters()
        ),
        "Permute output is a view of the input": modules["Permute([0, 2, 3, 1])"](x)._base is x,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(layers())
