"""Storages: list, tensors and memory-mapped files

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


def storages(capacity: int = 8, items: int = 11) -> dict[str, Any]:
    """Write `items` values into storages of `capacity` slots.

    Once full, the default writer (round robin) overwrites the oldest slot,
    so slot k holds the newest item whose number is k modulo capacity.
    ListStorage keeps arbitrary Python objects; the lazy tensor storages
    allocate preallocated tensors on the first write (hence "lazy"), in RAM
    or as files on disk that other processes can map.
    """
    out: dict[str, Any] = {}
    # A list storage of plain Python objects cannot be stacked into a tensor,
    # so the collate function returns the sampled items as a list.
    listed = rl_data.ReplayBuffer(storage=rb_mod.ListStorage(capacity), collate_fn=lambda x: x)
    for i in range(items):
        listed.add({"item": i})
    out["ListStorage contents"] = [listed.storage[k]["item"] for k in range(len(listed))]

    tensors = rl_data.ReplayBuffer(storage=rb_mod.LazyTensorStorage(capacity))
    tensors.extend(torch.arange(items))
    out["LazyTensorStorage contents"] = tensors.storage[:].clone()
    out["len(buffer)"] = len(tensors)

    with tempfile.TemporaryDirectory() as folder:
        memmap = rl_data.TensorDictReplayBuffer(
            storage=rb_mod.LazyMemmapStorage(capacity, scratch_dir=folder)
        )
        memmap.extend(tensordict.TensorDict(obs=torch.arange(items).float(), batch_size=[items]))
        out["LazyMemmapStorage contents"] = memmap.storage[:]["obs"].clone()
        out["files LazyMemmapStorage wrote"] = sorted(p.name for p in Path(folder).iterdir())
        # Release the memory maps before the folder is deleted (Windows
        # refuses to delete files that are still mapped).
        del memmap

    stacked = rl_data.ReplayBuffer(storage=rb_mod.LazyStackStorage(capacity))
    # Entries of different shapes: LazyStackStorage keeps them without padding.
    stacked.extend(
        tensordict.lazy_stack([tensordict.TensorDict(obs=torch.zeros(n)) for n in (2, 3, 4)])
    )
    # Ragged entries cannot form one tensor: read them back as a list.
    out["LazyStackStorage sample shapes"] = [
        tuple(t.shape) for t in stacked.sample(3).get("obs", as_list=True)
    ]
    out["all are Storage subclasses"] = all(
        isinstance(b.storage, rb_mod.Storage) for b in (listed, tensors, stacked)
    )
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(storages())
