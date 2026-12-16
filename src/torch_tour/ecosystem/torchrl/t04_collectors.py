"""torchrl/04 · Collectors.

A collector runs a policy in an environment and hands out batches of
transitions, so the training loop never deals with resets, devices or worker
processes. This topic iterates a collector batch by batch, reads the
trajectory ids it stamps on every step, writes straight into a replay buffer,
runs the same collection in two worker processes (synchronous and
asynchronous), shows when workers see new policy weights under each weight
synchronization scheme, evaluates a policy with Evaluator, and profiles a
collector with TorchRL's named ranges.

Docs: https://docs.pytorch.org/rl/stable/reference/collectors.html
      https://docs.pytorch.org/rl/stable/reference/collectors_basics.html
      https://docs.pytorch.org/rl/stable/reference/collectors_weightsync.html
      https://docs.pytorch.org/rl/stable/reference/collectors_eval.html
      https://docs.pytorch.org/rl/stable/reference/profiling.html
      https://docs.pytorch.org/rl/stable/reference/data_layout.html
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Any

import torch
from torch import nn

from torch_tour.ecosystem.torchrl.t01_envs_specs import make_point_mass
from torch_tour.env import Unavailable, optional_import
from torch_tour.registry import Api, Topic, demo

td_nn = optional_import("tensordict.nn")
rl_collectors = optional_import("torchrl.collectors")
collector_utils = optional_import("torchrl.collectors.utils")
rl_data = optional_import("torchrl.data")
weight_update = optional_import("torchrl.weight_update")

_C = "torchrl.collectors"

TOPIC = Topic(
    id="torchrl/04",
    title="Collectors",
    summary=(
        "Collector batch by batch (frames_per_batch, total_frames, init_random_frames), "
        "trajectory ids and split_trajectories, writing into a replay buffer with collection "
        "hooks, multi-process collection with MultiSyncCollector, MultiAsyncCollector and "
        "AsyncCollector, the weight synchronization schemes of torchrl.weight_update, "
        "Evaluator, and profiling with TORCHRL_PROFILING."
    ),
    requires=("lib:torchrl",),
    apis=(
        Api(f"{_C}.Collector"),
        Api(f"{_C}.Collector.update_policy_weights_"),
        Api(f"{_C}.Collector.shutdown"),
        Api(f"{_C}.BaseCollector"),
        Api(f"{_C}.MultiSyncCollector"),
        Api(f"{_C}.MultiAsyncCollector"),
        Api(f"{_C}.MultiCollector"),
        Api(f"{_C}.AsyncCollector"),
        Api(f"{_C}.Evaluator"),
        Api(f"{_C}.Evaluator.evaluate"),
        Api(f"{_C}.Evaluator.trigger_eval"),
        Api(f"{_C}.Evaluator.wait"),
        Api(f"{_C}.Evaluator.poll"),
        Api(f"{_C}.Evaluator.shutdown"),
        Api(f"{_C}.utils.split_trajectories"),
        Api("torchrl.data.find_start_stop_traj"),
        Api("torchrl.weight_update.SharedMemWeightSyncScheme"),
        Api("torchrl.weight_update.MultiProcessWeightSyncScheme"),
        Api("torchrl.weight_update.WeightSyncScheme"),
        Api("torchrl.data.ReplayBuffer"),
        Api("torchrl.data.LazyTensorStorage"),
    ),
    docs=(
        "https://docs.pytorch.org/rl/stable/reference/collectors.html",
        "https://docs.pytorch.org/rl/stable/reference/collectors_basics.html",
        "https://docs.pytorch.org/rl/stable/reference/collectors_weightsync.html",
        "https://docs.pytorch.org/rl/stable/reference/collectors_eval.html",
        "https://docs.pytorch.org/rl/stable/reference/profiling.html",
        "https://docs.pytorch.org/rl/stable/reference/data_layout.html",
    ),
)


def make_policy(bias: float = 0.0) -> Any:
    """A linear policy whose action is easy to recognize in collected data.

    Top-level (not a lambda) so worker processes started with spawn can build
    it too.
    """
    module = nn.Linear(4, 2)
    with torch.no_grad():
        # Zero weights and a constant bias: every action equals `bias`, which
        # makes "which weights did the worker use?" readable in the data.
        module.weight.zero_()
        module.bias.fill_(bias)
    return td_nn.TensorDictModule(module, in_keys=["observation"], out_keys=["action"])


# TorchRL 0.15 warns that 0.16 will append an InitTracker for every
# TensorDictModule policy. These policies keep no memory, so opt out.
_QUIET = {"auto_register_policy_transforms": False}


@demo("A collector, batch by batch")
def collector_basics(
    frames_per_batch: int = 40,
    total_frames: int = 200,
    init_random_frames: int = 40,
    max_steps: int = 15,
    seed: int = 0,
) -> dict[str, Any]:
    """Iterate a Collector and look at every batch it yields.

    `frames_per_batch` frames per iteration until `total_frames`; the first
    `init_random_frames` frames come from random actions (handy to fill a
    replay buffer before the policy means anything). Episodes run across
    batch boundaries: a batch is a slice of an endless stream, not a set of
    complete episodes.
    """
    torch.manual_seed(seed)
    policy = make_policy(bias=0.25)
    collector = rl_collectors.Collector(
        make_point_mass(max_steps=max_steps, seed=seed),
        policy,
        frames_per_batch=frames_per_batch,
        total_frames=total_frames,
        init_random_frames=init_random_frames,
        **_QUIET,
    )
    rows, ids = [], []
    frames = 0
    for i, batch in enumerate(collector):
        frames += batch.numel()
        traj = batch["collector", "traj_ids"]
        ids.append(traj)
        # The policy always outputs 0.25; anything else came from the
        # random policy used during init_random_frames.
        random_share = float((batch["action"] - 0.25).abs().gt(1e-6).any(-1).float().mean())
        rows.append(
            {
                "batch": i,
                "shape": str(tuple(batch.batch_size)),
                "frames so far": frames,
                "trajectory ids": f"{int(traj.min())} .. {int(traj.max())}",
                "episode ends in batch": int(batch["next", "done"].sum()),
                "share of random actions": random_share,
            }
        )
        # With a single in-process collector the policy object is shared, so
        # this is a no-op; with worker processes it pushes new weights.
        collector.update_policy_weights_()
    collector.shutdown()
    return {
        "batches": rows,
        "trajectory ids per step": torch.cat(ids),
        "collector type": type(collector).__name__,
        "is a BaseCollector": isinstance(collector, rl_collectors.BaseCollector),
    }


@demo("Trajectory ids, split_trajectories and the flat layout")
def trajectories(frames: int = 48, max_steps: int = 10, seed: int = 0) -> dict[str, Any]:
    """Three ways to find episodes in a flat batch.

    TorchRL's recommended layout keeps a batch flat and marks trajectory
    boundaries with ("collector", "traj_ids") and the done flags. The padded
    [n_traj, max_len] view from split_trajectories is legacy: it costs padding
    and a mask, so it is shown here only for comparison.
    """
    torch.manual_seed(seed)
    collector = rl_collectors.Collector(
        make_point_mass(max_steps=max_steps, seed=seed),
        make_policy(),
        frames_per_batch=frames,
        total_frames=frames,
        **_QUIET,
    )
    batch = next(iter(collector))
    collector.shutdown()
    traj = batch["collector", "traj_ids"]
    reward = batch["next", "reward"].squeeze(-1)
    # Per-episode returns straight from the flat batch: sum rewards by id.
    ids, inverse = traj.unique(return_inverse=True)
    returns = torch.zeros(len(ids)).index_add_(0, inverse, reward)
    padded = collector_utils.split_trajectories(batch.clone())
    nested = collector_utils.split_trajectories(batch.clone(), as_nested=True)
    done = batch["next", "done"].squeeze(-1)
    # at_capacity=False: a fresh batch, not a full ring buffer whose write
    # cursor would cut a trajectory (see torchrl/05).
    start, stop, lengths = rl_data.find_start_stop_traj(end=done, at_capacity=False)
    return {
        "traj_ids": traj,
        "done": done,
        "returns by traj id": {int(i): float(r) for i, r in zip(ids, returns, strict=True)},
        "padded shape (legacy)": tuple(padded.batch_size),
        "padded mask (True = real step)": padded["collector", "mask"],
        "padding share": float(1 - padded["collector", "mask"].float().mean()),
        "as_nested=True batch size": str(tuple(nested.batch_size)),
        "find_start_stop_traj: starts / stops / lengths": (
            start.tolist(),
            stop.tolist(),
            lengths.tolist(),
        ),
    }


@demo("Writing into a replay buffer, with collection hooks")
def collector_into_buffer(frames_per_batch: int = 30, batches: int = 4) -> dict[str, Any]:
    """Pass `replay_buffer=` and the collector extends it itself.

    The iteration then yields None (the data is already in the buffer), which
    saves a copy. `pre_collect_hook` and `post_collect_hook` run around every
    rollout: the place for instrumentation; `postproc` is the place to change
    the data.
    """
    buffer = rl_data.ReplayBuffer(storage=rl_data.LazyTensorStorage(10_000))
    # Hooks return nothing and must not change the batch; they only record.
    events: list[str] = []
    collector = rl_collectors.Collector(
        make_point_mass(),
        make_policy(),
        frames_per_batch=frames_per_batch,
        total_frames=frames_per_batch * batches,
        replay_buffer=buffer,
        pre_collect_hook=lambda: events.append("pre"),
        post_collect_hook=lambda td: events.append(f"post {tuple(td.batch_size)}"),
        **_QUIET,
    )
    yielded, sizes = [], []
    for item in collector:
        yielded.append(type(item).__name__)
        sizes.append(len(buffer))
    collector.shutdown()
    return {
        "what iteration yields": yielded,
        "buffer size after each batch": sizes,
        "hook calls": events,
        "sample from the buffer": tuple(buffer.sample(8).batch_size),
    }


@demo(
    "Several worker processes: sync, async and AsyncCollector",
    slow=True,
    fast={"total_frames": 80},
)
def multi_process(
    kind: str = "sync", workers: int = 2, frames_per_batch: int = 40, total_frames: int = 160
) -> dict[str, Any]:
    """The same collection in worker processes.

    `Collector(num_collectors=N, sync=True)` builds a MultiSyncCollector:
    each batch has frames from every worker (shape [workers, frames]), the
    right choice for on-policy methods. `sync=False` builds a
    MultiAsyncCollector that yields whichever worker finished first, so the
    policy may lag a little (fine for off-policy methods). AsyncCollector runs
    one collector in a background process while the main process trains.
    Workers start with spawn, so the env and policy factories are top-level
    functions.
    """
    start = time.perf_counter()
    if kind == "async-collector":
        collector = rl_collectors.AsyncCollector(
            make_point_mass,
            make_policy(),
            frames_per_batch=frames_per_batch,
            total_frames=total_frames,
        )
    elif kind in ("sync", "async"):
        collector = rl_collectors.Collector(
            make_point_mass,
            make_policy(),
            num_collectors=workers,
            sync=kind == "sync",
            frames_per_batch=frames_per_batch,
            total_frames=total_frames,
            # atomic=True: workers keep their own copy of the weights (the
            # 0.16 default; 0.15 warns when it is left unset).
            weight_sync_schemes={"policy": weight_update.SharedMemWeightSyncScheme(atomic=True)},
            **_QUIET,
        )
    else:
        raise ValueError(f"unknown kind {kind!r}; choose sync, async or async-collector")
    ready = time.perf_counter() - start
    rows = []
    for i, batch in enumerate(collector):
        rows.append(
            {
                "batch": i,
                "shape": str(tuple(batch.batch_size)),
                "trajectory ids": sorted(set(batch["collector", "traj_ids"].flatten().tolist())),
                "seconds since start": time.perf_counter() - start,
            }
        )
    collector.shutdown()
    return {
        "collector type": type(collector).__name__,
        "is a MultiCollector": isinstance(collector, rl_collectors.MultiCollector),
        "seconds to build": ready,
        "batches": rows,
    }


@demo("When do workers see new weights? Weight sync schemes", slow=True, fast={"batches": 5})
def weight_sync(scheme: str = "shared memory, atomic", batches: int = 6) -> dict[str, Any]:
    """Change the policy in the main process and watch which batches use the change.

    The policy outputs a constant action (its bias). After batch 1 the bias
    is changed in place, as an optimizer step would; after batch 3
    `update_policy_weights_()` is called. The mean action of each batch shows
    which weights the workers used.
    """
    schemes = {
        # Workers copy the weights only when told to: the copy they run is
        # always one complete version.
        "shared memory, atomic": lambda: weight_update.SharedMemWeightSyncScheme(atomic=True),
        # Workers read the main process's tensors in place: they see every
        # change at once, update_policy_weights_ or not.
        "shared memory, in place": lambda: weight_update.SharedMemWeightSyncScheme(atomic=False),
        # Weights are copied through multiprocessing queues on each update.
        "multiprocess queues": lambda: weight_update.MultiProcessWeightSyncScheme(),
    }
    if scheme not in schemes:
        raise ValueError(f"unknown scheme {scheme!r}; choose one of {sorted(schemes)}")
    chosen = schemes[scheme]()
    policy = make_policy(bias=0.1)
    collector = rl_collectors.Collector(
        make_point_mass,
        policy,
        num_collectors=2,
        sync=True,
        frames_per_batch=20,
        total_frames=20 * batches,
        weight_sync_schemes={"policy": chosen},
        **_QUIET,
    )
    rows = []
    for i, batch in enumerate(collector):
        event = ""
        if i == 1:
            with torch.no_grad():
                policy.module.bias.fill_(0.5)
            event = "bias set to 0.5 in the main process"
        if i == 3:
            collector.update_policy_weights_()
            event = "update_policy_weights_()"
        rows.append(
            {"batch": i, "mean action": float(batch["action"].mean()), "after this batch": event}
        )
    collector.shutdown()
    return {
        "scheme class": type(chosen).__name__,
        "is a WeightSyncScheme": isinstance(chosen, weight_update.WeightSyncScheme),
        "batches": rows,
    }


@demo("Evaluator: deterministic evaluation, blocking or in the background")
def evaluator(trajectories: int = 3, max_steps: int = 20, bias: float = 0.0) -> dict[str, Any]:
    """Evaluation rollouts with their own env, run inline or in a thread.

    Evaluator defaults to the DETERMINISTIC exploration type, so it measures
    the policy without exploration noise. `trigger_eval` starts a rollout in
    a background thread and returns at once; `poll` checks for a result
    without waiting and `wait` blocks.
    """
    ev = rl_collectors.Evaluator(
        make_point_mass(max_steps=max_steps),
        make_policy(bias=bias),
        num_trajectories=trajectories,
        max_steps=max_steps,
        # Options for the collector the Evaluator builds internally: the flat
        # trajectory layout (the 0.16 default) and no automatic InitTracker.
        collector_kwargs={"traj_format": "cat", **_QUIET},
    )
    try:
        blocking = ev.evaluate(step=0)
        ev.trigger_eval(step=1)
        polled_at_once = ev.poll()
        background = ev.wait(timeout=60)
    finally:
        ev.shutdown()
    return {
        "evaluate(step=0)": blocking,
        "poll() right after trigger_eval": "None (still running)"
        if polled_at_once is None
        else polled_at_once,
        "wait() result": background,
    }


def _profile_rows(frames: int) -> list[dict[str, Any]]:
    """Profile a collector in this process and keep TorchRL's named ranges."""
    collector = rl_collectors.Collector(
        make_point_mass(), make_policy(), frames_per_batch=50, total_frames=frames, **_QUIET
    )
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        for _ in collector:
            pass
    collector.shutdown()
    rows = [
        {"range": e.key, "calls": e.count, "total ms": e.cpu_time_total / 1000}
        for e in prof.key_averages()
        # TorchRL's ranges are named Class.method; torch's own ops start with aten::.
        if e.key.split(".")[0]
        in {"Collector", "EnvBase", "TransformedEnv", "ParallelEnv", "SerialEnv"}
    ]
    return sorted(rows, key=lambda r: -r["total ms"])


@demo("Profiling a collector with TORCHRL_PROFILING", slow=True, fast={"frames": 100})
def profiling(frames: int = 400) -> dict[str, Any]:
    """TorchRL's named ranges, which only exist when TORCHRL_PROFILING=1 at import.

    The variable is read once when torchrl is imported, so this process (where
    torchrl is already loaded) cannot switch it on. The demo starts a fresh
    Python process with the variable set and profiles there, and profiles the
    same collector here for comparison: without the variable the trace holds
    only torch's own ops.
    """
    here = _profile_rows(frames)
    env = {**os.environ, "TORCHRL_PROFILING": "1"}
    # -m runs this module as a script; its __main__ block prints the rows.
    done = subprocess.run(
        [sys.executable, "-m", __name__, "profile", str(frames)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    if done.returncode != 0:
        raise Unavailable(
            f"The profiling subprocess failed: {done.stderr.strip().splitlines()[-1:]}"
        )
    armed = json.loads(done.stdout.strip().splitlines()[-1])
    return {
        "named ranges with TORCHRL_PROFILING=1": armed,
        "named ranges in this process": here or "none: the instrumentation is a no-op here",
    }


if __name__ == "__main__" and sys.argv[1:2] == ["profile"]:
    print(json.dumps(_profile_rows(int(sys.argv[2]))))
