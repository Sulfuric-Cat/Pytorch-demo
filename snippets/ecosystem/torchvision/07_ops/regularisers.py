"""DropBlock and stochastic depth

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


def regularisers(p: float = 0.2, block_size: int = 5, seed: int = 0) -> dict[str, Any]:
    """What DropBlock and StochasticDepth zero out, compared with plain dropout.

    Dropout removes single pixels, which neighbouring activations easily make
    up for in a convolutional map. DropBlock removes square blocks, so whole
    regions vanish. Stochastic depth drops the entire residual branch of a
    sample ("row") or of the batch ("batch"). All three rescale what is kept,
    so the expected value is unchanged; in eval mode they do nothing.
    """
    ones = torch.ones(1, 1, 48, 48)
    with seeded(seed):
        dropout = nnf.dropout(ones, p)
        block = ops.drop_block2d(ones, p, block_size)
        # Both functions reject an even block_size. drop_block3d first shrinks the
        # block to the volume's depth, so the depth (9) is odd as well.
        block3d = ops.drop_block3d(torch.ones(1, 1, 9, 24, 24), p, block_size)
        batch = torch.ones(1000, 4)
        row = ops.stochastic_depth(batch, p, "row")
        whole = [bool(ops.stochastic_depth(batch, p, "batch").sum() == 0) for _ in range(200)]
    return {
        "dropout": dropout[0, 0],
        "drop_block2d": block[0, 0],
        "drop_block3d (first frame)": block3d[0, 0, 0],
        "kept scale": float(block.max()),
        "share zeroed: dropout, drop_block2d": (
            float((dropout == 0).float().mean()),
            float((block == 0).float().mean()),
        ),
        "stochastic_depth 'row': share of samples dropped": float((row.sum(1) == 0).float().mean()),
        "stochastic_depth 'batch': share of calls dropping all": sum(whole) / len(whole),
        "eval mode is the identity": bool(
            torch.equal(ops.drop_block2d(ones, p, block_size, training=False), ones)
            and torch.equal(ops.stochastic_depth(batch, p, "row", training=False), batch)
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(regularisers())
