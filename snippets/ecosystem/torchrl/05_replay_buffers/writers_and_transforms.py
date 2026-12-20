"""Writers, transforms and ensembles

From torch-tour torchrl/05, Replay buffers. Runs on its own; needs tensordict, torch, torchrl.

Generated from src/torch_tour/ecosystem/torchrl/t05_replay_buffers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import torch
import torchrl.data as rl_data
import torchrl.data.replay_buffers as rb_mod
import torchrl.envs.transforms as T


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


def writers_and_transforms(seed: int = 0) -> dict[str, Any]:
    """Change where data goes in, and what comes out.

    TensorDictMaxValueWriter keeps the highest-ranked entries instead of the
    newest (a "best episodes" buffer). Buffer transforms run on sampled data
    (forward) or on written data (inverse, e.g. Reward2GoTransform, which
    needs the whole trajectory). An ensemble samples from several buffers.
    """
    torch.manual_seed(seed)
    best = rl_data.TensorDictReplayBuffer(
        storage=rb_mod.LazyTensorStorage(3),
        writer=rb_mod.TensorDictMaxValueWriter(rank_key="score"),
    )
    for score in (5.0, 1.0, 9.0, 3.0, 7.0):
        best.add(tensordict.TensorDict(score=torch.tensor(score)))

    plain = rl_data.TensorDictReplayBuffer(
        storage=rb_mod.LazyTensorStorage(3), writer=rb_mod.TensorDictRoundRobinWriter()
    )
    for score in (5.0, 1.0, 9.0, 3.0, 7.0):
        plain.add(tensordict.TensorDict(score=torch.tensor(score)))

    data = episodes((4, 3))
    doubled = rl_data.TensorDictReplayBuffer(storage=rb_mod.LazyTensorStorage(20), batch_size=4)
    doubled.append_transform(lambda td: td.set("obs_x2", td["obs"] * 2))
    doubled.extend(data)

    to_go = rl_data.ReplayBuffer(
        storage=rb_mod.LazyTensorStorage(20),
        transform=T.Reward2GoTransform(gamma=0.5, out_keys=["reward_to_go"]),
    )
    # Reward2Go needs a time dimension: one row of 7 steps (two episodes).
    to_go.extend(data.unsqueeze(0))

    ensemble = rl_data.ReplayBufferEnsemble(
        rl_data.ReplayBuffer(storage=rb_mod.LazyTensorStorage(10)),
        rl_data.ReplayBuffer(storage=rb_mod.LazyTensorStorage(10)),
        batch_size=6,
        sample_from_all=True,
    )
    ensemble[0].extend(torch.zeros(5))
    ensemble[1].extend(torch.ones(5))
    return {
        "RoundRobinWriter keeps the newest": sorted(plain.storage[:]["score"].tolist()),
        "TensorDictMaxValueWriter keeps the best": sorted(best.storage[:]["score"].tolist()),
        "default writer class": type(
            rl_data.ReplayBuffer(storage=rb_mod.LazyTensorStorage(2)).writer
        ).__name__,
        "RoundRobinWriter is a Writer": issubclass(rb_mod.RoundRobinWriter, rb_mod.Writer),
        "transform adds on sample": sorted(doubled.sample().keys()),
        "reward to go (gamma 0.5, rewards all 1)": to_go.storage[:]["reward_to_go"].squeeze(),
        "ensemble sample (one row per buffer)": ensemble.sample(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(writers_and_transforms())
