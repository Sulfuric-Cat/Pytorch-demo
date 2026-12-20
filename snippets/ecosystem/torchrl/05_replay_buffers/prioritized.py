"""Prioritized replay: sampling by priority

From torch-tour torchrl/05, Replay buffers. Runs on its own; needs tensordict, torch, torchrl.

Generated from src/torch_tour/ecosystem/torchrl/t05_replay_buffers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import torch
import torchrl.data as rl_data
import torchrl.data.replay_buffers as rb_mod


def prioritized(
    alpha: float = 0.7, beta: float = 0.5, size: int = 16, samples: int = 2000
) -> dict[str, Any]:
    """Draw item i with probability p_i^alpha / sum_j p_j^alpha.

    Items with large TD errors get replayed more often (alpha=0 is uniform,
    alpha=1 fully proportional). The importance weights (N * P(i))^-beta,
    divided by their maximum, undo part of that bias in the loss.
    """
    torch.manual_seed(0)
    buffer = rl_data.PrioritizedReplayBuffer(
        alpha=alpha, beta=beta, storage=rb_mod.LazyTensorStorage(size), batch_size=8
    )
    buffer.extend(torch.arange(size))
    # New items get the maximum priority seen so far, so each is replayed at
    # least once soon; here every priority is set explicitly afterwards.
    priorities = torch.linspace(0.1, 2.0, size)
    buffer.update_priority(torch.arange(size), priorities)
    counts = torch.zeros(size)
    weights = torch.zeros(size)
    draws = max(1, samples // 8)
    for _ in range(draws):
        _, info = buffer.sample(return_info=True)
        counts.index_add_(0, info["index"], torch.ones(len(info["index"])))
        weights[info["index"]] = info["priority_weight"]
    p = priorities**alpha
    expected = p / p.sum() * draws * 8

    td_buffer = rl_data.TensorDictPrioritizedReplayBuffer(
        alpha=alpha,
        beta=beta,
        storage=rb_mod.LazyTensorStorage(size),
        batch_size=4,
        priority_key="td_error",
    )
    td_buffer.extend(tensordict.TensorDict(x=torch.arange(size), batch_size=[size]))
    batch = td_buffer.sample()
    # The usual loop: compute the TD error, write it into the sample, and let
    # the buffer read the priorities from the "td_error" key by index.
    batch["td_error"] = torch.full((4,), 5.0)
    td_buffer.update_tensordict_priority(batch)
    return {
        "priorities": priorities,
        "times sampled": counts,
        "expected": expected,
        "importance weight per index": weights,
        "sampler class": type(buffer.sampler).__name__,
        "is a PrioritizedSampler": isinstance(buffer.sampler, rb_mod.PrioritizedSampler),
        "TensorDict buffer adds keys": sorted(set(batch.keys()) - {"x"}),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(prioritized())
