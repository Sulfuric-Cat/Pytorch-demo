"""torchrl/05 · Replay buffers.

Off-policy algorithms learn from past experience, and the replay buffer is
where it lives. TorchRL splits a buffer into three exchangeable parts: a
storage (where the data sits: a Python list, preallocated tensors or memory
mapped files on disk), a sampler (which indices to draw: uniform, without
replacement, contiguous trajectory slices, or by priority) and a writer
(where new data goes: a ring buffer, or keep only the best). This topic swaps
each part and shows the effect, then checkpoints a buffer to disk and back.

Docs: https://docs.pytorch.org/rl/stable/reference/data.html
      https://docs.pytorch.org/rl/stable/reference/data_layout.html
      https://docs.pytorch.org/rl/stable/tutorials/rb_tutorial.html
"""

from __future__ import annotations

import tempfile
import warnings
from pathlib import Path
from typing import Any

import torch

from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

tensordict = optional_import("tensordict")
rl_data = optional_import("torchrl.data")
rb_mod = optional_import("torchrl.data.replay_buffers")
T = optional_import("torchrl.envs.transforms")

_RB = "torchrl.data.replay_buffers"

TOPIC = Topic(
    id="torchrl/05",
    title="Replay buffers",
    summary=(
        "ReplayBuffer and TensorDictReplayBuffer; ListStorage, LazyTensorStorage and "
        "LazyMemmapStorage (in a temporary folder) and how a full storage wraps around; "
        "RandomSampler, SamplerWithoutReplacement and SliceSampler for trajectory slices; "
        "PrioritizedReplayBuffer with priority updates and the sampling distribution it "
        "produces; writers, buffer transforms, ensembles, and checkpointing with dumps / loads."
    ),
    requires=("lib:torchrl",),
    apis=(
        Api("torchrl.data.ReplayBuffer"),
        Api("torchrl.data.ReplayBuffer.add"),
        Api("torchrl.data.ReplayBuffer.extend"),
        Api("torchrl.data.ReplayBuffer.sample"),
        Api("torchrl.data.ReplayBuffer.dumps"),
        Api("torchrl.data.ReplayBuffer.loads"),
        Api("torchrl.data.ReplayBuffer.append_transform"),
        Api("torchrl.data.TensorDictReplayBuffer"),
        Api("torchrl.data.PrioritizedReplayBuffer"),
        Api("torchrl.data.PrioritizedReplayBuffer.update_priority"),
        Api("torchrl.data.TensorDictPrioritizedReplayBuffer"),
        Api("torchrl.data.TensorDictPrioritizedReplayBuffer.update_tensordict_priority"),
        Api("torchrl.data.ReplayBufferEnsemble"),
        Api(f"{_RB}.Storage"),
        Api(f"{_RB}.ListStorage"),
        Api(f"{_RB}.LazyTensorStorage"),
        Api(f"{_RB}.LazyMemmapStorage"),
        Api(f"{_RB}.LazyStackStorage"),
        Api(f"{_RB}.Sampler"),
        Api(f"{_RB}.RandomSampler"),
        Api(f"{_RB}.SamplerWithoutReplacement"),
        Api(f"{_RB}.SliceSampler"),
        Api(f"{_RB}.SliceSamplerWithoutReplacement"),
        Api(f"{_RB}.PrioritizedSampler"),
        Api(f"{_RB}.Writer"),
        Api(f"{_RB}.RoundRobinWriter"),
        Api(f"{_RB}.TensorDictRoundRobinWriter"),
        Api(f"{_RB}.TensorDictMaxValueWriter"),
        Api("torchrl.envs.transforms.Reward2GoTransform"),
    ),
    docs=(
        "https://docs.pytorch.org/rl/stable/reference/data.html",
        "https://docs.pytorch.org/rl/stable/reference/data_layout.html",
        "https://docs.pytorch.org/rl/stable/tutorials/rb_tutorial.html",
    ),
)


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


@demo("Storages: list, tensors and memory-mapped files")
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


@demo("Samplers: with and without replacement")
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


@demo("SliceSampler: contiguous slices that respect trajectory boundaries")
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


@demo("Prioritized replay: sampling by priority", fast={"samples": 300})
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


@demo("Writers, transforms and ensembles")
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


@demo("Checkpointing a buffer with dumps and loads")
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
