"""Ragged batch versus padding: memory and wasted compute

From torch-tour core/11, Masked and nested tensors. Runs on its own; needs torch.

Generated from src/torch_tour/core/t11_masked_nested.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import time
from typing import Any

import torch
from torch import nn


def padding_cost(
    batch: int = 32, mean_length: int = 40, max_length: int = 256, features: int = 64, seed: int = 0
) -> dict[str, Any]:
    """How much of a padded batch is padding, for a long-tailed length distribution.

    Real sequence lengths are skewed: most are short, a few are long, and the
    longest one sets the padded width for everybody. Linear layers cost
    tokens x features^2; attention costs length^2 per sequence. The timing
    runs one linear layer both ways and is noisy; it is reported, not asserted.
    """
    g = torch.Generator().manual_seed(seed)
    # Exponential lengths: a long tail, clipped to [1, max_length].
    draws = torch.empty(batch).exponential_(1 / mean_length, generator=g)
    lengths = draws.ceil().clamp(1, max_length).long()
    longest = int(lengths.max())
    tokens = int(lengths.sum())
    seqs = [torch.randn(int(n), features, generator=g) for n in lengths]

    nt = torch.nested.nested_tensor(seqs, layout=torch.jagged)
    padded = torch.nested.to_padded_tensor(nt, 0.0)
    nested_bytes = nt.values().nbytes + nt.offsets().nbytes
    padded_bytes = padded.nbytes
    # A boolean key-padding mask is extra memory the nested version never needs.
    mask_bytes = batch * longest

    linear = nn.Linear(features, features)
    with torch.no_grad():

        def run(x: torch.Tensor) -> float:
            start = time.perf_counter()
            for _ in range(3):
                linear(x)
            return (time.perf_counter() - start) / 3

        run(nt), run(padded)  # warm-up
        nested_seconds, padded_seconds = run(nt), run(padded)

    attention_nested = int((lengths.double() ** 2).sum())
    attention_padded = batch * longest**2
    return {
        "lengths": lengths,
        "costs": {
            "elements stored": (tokens * features, batch * longest * features),
            "linear-layer multiply-adds": (tokens * features**2, batch * longest * features**2),
            "attention score entries": (attention_nested, attention_padded),
        },
        "longest sequence (padded width)": longest,
        "real tokens": tokens,
        "padded slots": batch * longest,
        "share of padded batch that is padding": round(1 - tokens / (batch * longest), 3),
        "bytes: nested (values + offsets)": nested_bytes,
        "bytes: padded (+ bool mask)": (padded_bytes, mask_bytes),
        "attention work, padded / nested": round(attention_padded / attention_nested, 1),
        "Linear time, nested (ms, noisy)": round(1000 * nested_seconds, 3),
        "Linear time, padded (ms, noisy)": round(1000 * padded_seconds, 3),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(padding_cost())
