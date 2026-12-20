"""Samplers: with and without replacement

From torch-tour torchrl/05, Replay buffers. Runs on its own; needs torch, torchrl.

Generated from src/torch_tour/ecosystem/torchrl/t05_replay_buffers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchrl.data as rl_data
import torchrl.data.replay_buffers as rb_mod


def samplers(
    size: int = 12, batch_size: int = 4, batches: int = 6, seed: int = 0
) -> dict[str, Any]:
    """Which indices each sampler draws over several batches.

    RandomSampler draws with replacement: some items repeat in a batch and
    others wait a long time. SamplerWithoutReplacement walks through a
    shuffled permutation, an epoch over the buffer, like a DataLoader.
    """
    out: dict[str, Any] = {}
    for name, sampler in {
        "RandomSampler": rb_mod.RandomSampler(),
        "SamplerWithoutReplacement": rb_mod.SamplerWithoutReplacement(),
    }.items():
        buffer = rl_data.ReplayBuffer(
            storage=rb_mod.LazyTensorStorage(size),
            sampler=sampler,
            batch_size=batch_size,
            # A private generator: reproducible draws without touching the
            # global random state.
            generator=torch.Generator().manual_seed(seed),
        )
        buffer.extend(torch.arange(size))
        drawn = torch.stack([buffer.sample() for _ in range(batches)])
        out[name] = {
            "batches": drawn,
            "times each index was drawn": torch.bincount(drawn.flatten(), minlength=size),
            "is a Sampler": isinstance(sampler, rb_mod.Sampler),
        }
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(samplers())
