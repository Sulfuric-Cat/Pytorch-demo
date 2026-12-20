"""Microbatches: how a schedule splits and merges a batch

From torch-tour core/46, Pipelining and distributed checkpoint. Runs on its own; needs torch.

Generated from src/torch_tour/core/t46_pipelining_dcp.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.distributed.pipelining.microbatch import (
    TensorChunkSpec,
    merge_chunks,
    split_args_kwargs_into_chunks,
)


def microbatches(batch: int = 8, chunks: int = 4) -> dict[str, Any]:
    """The helpers every schedule uses on its inputs and outputs, run locally."""
    x = torch.arange(float(batch * 2)).reshape(batch, 2)
    mask = torch.arange(batch) % 2 == 0
    # Positional args and kwargs are split along dim 0 unless a TensorChunkSpec
    # says otherwise; a non-tensor value would be copied to every chunk.
    args_chunks, kwargs_chunks = split_args_kwargs_into_chunks(
        (x,), {"mask": mask}, chunks, args_chunk_spec=(TensorChunkSpec(0),)
    )
    outputs = [a[0] * 10 for a in args_chunks]
    merged = merge_chunks(outputs, TensorChunkSpec(0))
    return {
        "x": x,
        "microbatch shapes": [tuple(a[0].shape) for a in args_chunks],
        "mask of microbatch 0": kwargs_chunks[0]["mask"].tolist(),
        # Sizes differ by at most one: 10 rows in 4 chunks gives 3, 3, 2, 2
        # (like torch.tensor_split, unlike torch.chunk's 3, 3, 3, 1).
        "merge_chunks(x * 10) == x * 10": torch.equal(merged, x * 10),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(microbatches())
