"""SliceSampler: contiguous slices that respect trajectory boundaries

From torch-tour torchrl/05, Replay buffers. Runs on its own; needs tensordict, torch, torchrl.

Generated from src/torch_tour/ecosystem/torchrl/t05_replay_buffers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from typing import Any

import tensordict
import torch
import torchrl.data as rl_data
import torchrl.data.replay_buffers as rb_mod


def episodes(lengths: tuple[int, ...] = (6, 9, 4, 11)) -> Any:
    """Fake trajectories laid end to end, the flat layout collectors produce.

    `episode` is the trajectory id, `obs` the step within the episode, and
    ("next", "done") marks each episode's last step.
    """
    ids = torch.cat([torch.full((n,), i) for i, n in enumerate(lengths)])
    steps = torch.cat([torch.arange(n) for n in lengths])
    done = torch.zeros(len(ids), 1, dtype=torch.bool)
    done[torch.tensor(lengths).cumsum(0) - 1] = True
    return tensordict.TensorDict(
        {
            "obs": steps.float().unsqueeze(-1),
            "episode": ids,
            ("next", "done"): done,
            ("next", "reward"): torch.ones(len(ids), 1),
        },
        batch_size=[len(ids)],
    )


def slice_sampling(slice_len: int = 4, num_slices: int = 3, seed: int = 0) -> dict[str, Any]:
    """Sample sub-trajectories for recurrent policies and n-step targets.

    The sampler finds the episodes from a trajectory-id key (or from the done
    flags) and only draws slices that lie inside one episode. The default
    flat output concatenates the slices; output_layout="batch_time" returns
    them as rows, padded (with a mask) when strict_length=False lets a short
    episode contribute.
    """
    torch.manual_seed(seed)
    data = episodes()
    flat = rl_data.TensorDictReplayBuffer(
        storage=rb_mod.LazyTensorStorage(100),
        sampler=rb_mod.SliceSampler(slice_len=slice_len, traj_key="episode"),
        batch_size=slice_len * num_slices,
    )
    flat.extend(data)
    sample = flat.sample()
    from_done = rl_data.TensorDictReplayBuffer(
        storage=rb_mod.LazyTensorStorage(100),
        # Without a trajectory key the boundaries come from the done flags.
        sampler=rb_mod.SliceSampler(slice_len=slice_len, end_key=("next", "done")),
        batch_size=slice_len * num_slices,
    )
    from_done.extend(data)
    rows = rl_data.TensorDictReplayBuffer(
        storage=rb_mod.LazyTensorStorage(100),
        sampler=rb_mod.SliceSampler(
            num_slices=num_slices,
            traj_key="episode",
            strict_length=False,
            output_layout="batch_time",
        ),
        batch_size=num_slices * 8,
    )
    rows.extend(data)
    with warnings.catch_warnings():
        # A short episode can make a slice shorter than requested; the
        # sampler warns once, and the mask below shows it.
        warnings.simplefilter("ignore")
        structured = rows.sample()
    once = rl_data.TensorDictReplayBuffer(
        storage=rb_mod.LazyTensorStorage(100),
        sampler=rb_mod.SliceSamplerWithoutReplacement(slice_len=2, traj_key="episode"),
        batch_size=2 * len(set(data["episode"].tolist())),
    )
    once.extend(data)
    return {
        "stored episode ids": data["episode"],
        "flat sample: episode": sample["episode"],
        "flat sample: step in episode": sample["obs"].squeeze(-1).long(),
        "boundaries from done: episode": from_done.sample()["episode"],
        "batch_time sample shape": tuple(structured.batch_size),
        "batch_time episode ids": structured["episode"],
        "batch_time mask": structured.get(("collector", "mask"), None),
        "SliceSamplerWithoutReplacement: one slice per episode": once.sample()["episode"].tolist(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(slice_sampling())
