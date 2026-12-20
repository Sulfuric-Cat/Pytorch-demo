"""Checkpointing a buffer with dumps and loads

From torch-tour torchrl/05, Replay buffers. Runs on its own; needs tensordict, torch, torchrl.

Generated from src/torch_tour/ecosystem/torchrl/t05_replay_buffers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import tensordict
import torch
import torchrl.data as rl_data
import torchrl.data.replay_buffers as rb_mod


def checkpointing(items: int = 10, seed: int = 0) -> dict[str, Any]:
    """Save a buffer to a folder and restore it into a fresh one.

    `dumps` writes the storage, the writer's cursor and the sampler's state
    (for example priorities), so training resumes with the same replay
    contents; a checkpoint of the networks alone would restart with an empty
    buffer.
    """
    torch.manual_seed(seed)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        buffer = rl_data.TensorDictPrioritizedReplayBuffer(
            alpha=0.7,
            beta=0.5,
            storage=rb_mod.LazyMemmapStorage(32, scratch_dir=root / "live"),
            batch_size=4,
        )
        buffer.extend(tensordict.TensorDict(obs=torch.randn(items, 3), batch_size=[items]))
        buffer.update_priority(torch.arange(items), torch.arange(1, items + 1).float())
        buffer.dumps(root / "checkpoint")
        files = sorted(
            p.relative_to(root / "checkpoint").as_posix() for p in (root / "checkpoint").rglob("*")
        )
        # The restored buffer needs its own scratch folder: two memmap
        # storages must not share files.
        restored = rl_data.TensorDictPrioritizedReplayBuffer(
            alpha=0.7,
            beta=0.5,
            storage=rb_mod.LazyMemmapStorage(32, scratch_dir=root / "restored"),
            batch_size=4,
        )
        restored.loads(root / "checkpoint")
        same_data = torch.equal(buffer.storage[:items]["obs"], restored.storage[:items]["obs"])
        # The sampler's state_dict holds its sum tree: entry i is p_i^alpha.
        trees = [b.sampler.state_dict()["_sum_tree"] for b in (buffer, restored)]
        same_priorities = [trees[0][i] for i in range(items)] == [trees[1][i] for i in range(items)]
        result = {
            "files in the checkpoint": files,
            "restored length": len(restored),
            "same data": same_data,
            "same priorities (p_i^alpha from the sum tree)": same_priorities,
            "write cursor carried over": buffer.writer.state_dict() == restored.writer.state_dict(),
        }
        del buffer, restored
    return result


if __name__ == "__main__":
    from pprint import pprint

    pprint(checkpointing())
