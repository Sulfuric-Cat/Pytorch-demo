"""torchrl/07 · PPO from start to finish.

Proximal Policy Optimization is the default on-policy algorithm: collect a
batch with the current policy, compute advantages with GAE, then take
several epochs of minibatch steps on a clipped objective that keeps the new
policy close to the one that collected the data. This topic assembles it from
the parts of the previous topics (env and transforms, a TanhNormal actor and
a critic, a collector, a replay buffer used as a minibatcher, GAE and
ClipPPOLoss) and trains it live, on the point mass from torchrl/01 by
default or on PendulumEnv.

Docs: https://docs.pytorch.org/rl/stable/tutorials/coding_ppo.html
      https://docs.pytorch.org/rl/stable/reference/objectives.html
      https://docs.pytorch.org/rl/stable/reference/collectors.html
"""

from __future__ import annotations

import contextlib
import functools
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from torch_tour.ecosystem.torchrl.t01_envs_specs import make_point_mass
from torch_tour.env import optional_import, pick_device
from torch_tour.registry import Api, Topic, demo

td_nn = optional_import("tensordict.nn")
rl_collectors = optional_import("torchrl.collectors")
rl_data = optional_import("torchrl.data")
rb_mod = optional_import("torchrl.data.replay_buffers")
rl_envs = optional_import("torchrl.envs")
rl_modules = optional_import("torchrl.modules")
td_modules = optional_import("torchrl.modules.tensordict_module")
O = optional_import("torchrl.objectives")  # noqa: E741
value_mod = optional_import("torchrl.objectives.value")

TOPIC = Topic(
    id="torchrl/07",
    title="PPO from start to finish",
    summary=(
        "A complete PPO: environment with transforms, TanhNormal actor and value critic, "
        "Collector, GAE, a replay buffer used as a minibatcher, ClipPPOLoss, gradient "
        "clipping and deterministic evaluation, trained live with reward, loss, entropy, KL "
        "and clip-fraction curves and optional TensorBoard logging."
    ),
    requires=("lib:torchrl",),
    apis=(
        Api("torchrl.collectors.Collector"),
        Api("torchrl.objectives.ClipPPOLoss"),
        Api("torchrl.objectives.value.GAE"),
        Api("torchrl.data.ReplayBuffer"),
        Api("torchrl.data.replay_buffers.LazyTensorStorage"),
        Api("torchrl.data.replay_buffers.SamplerWithoutReplacement"),
        Api("torchrl.modules.tensordict_module.ProbabilisticActor"),
        Api("torchrl.modules.TanhNormal"),
        Api("torchrl.modules.ValueOperator"),
        Api("torchrl.modules.MLP"),
        Api("torchrl.modules.NormalParamExtractor"),
        Api("torchrl.envs.TransformedEnv"),
        Api("torchrl.envs.PendulumEnv"),
        Api("torchrl.envs.transforms.UnaryTransform"),
        Api("torchrl.envs.transforms.CatTensors"),
        Api("torchrl.envs.transforms.StepCounter"),
        Api("torchrl.envs.transforms.RewardSum"),
        Api("torchrl.envs.set_exploration_type"),
        Api("torch.utils.tensorboard.writer.SummaryWriter.add_scalar"),
    ),
    docs=(
        "https://docs.pytorch.org/rl/stable/tutorials/coding_ppo.html",
        "https://docs.pytorch.org/rl/stable/reference/objectives.html",
        "https://arxiv.org/abs/1707.06347",
    ),
)


@contextlib.contextmanager
def one_thread() -> Iterator[None]:
    """Run tiny-network training on one thread, restoring the setting afterwards.

    With networks this small, handing work to the thread pool costs more than
    the arithmetic, and on a busy machine those hand-offs can stall. The
    thread count is process-wide state, so it is always put back.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def stepwise_one_thread(fn: Callable[..., Iterator[Any]]) -> Callable[..., Iterator[Any]]:
    """Make a training generator compute each step inside `one_thread`.

    The thread count is restored before every yield, so code consuming the
    records (plotting, other notebook cells) never sees the changed setting.
    """

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Iterator[Any]:
        steps = fn(*args, **kwargs)
        while True:
            with one_thread():
                record = next(steps, None)
            if record is None:
                return
            yield record

    return wrapper


def make_env(task: str = "point-mass", seed: int = 0) -> Any:
    """The training environment, observation always under "observation".

    PendulumEnv keeps its state as an angle and never ends an episode, so the
    transforms build the usual [sin, cos, angular velocity] observation (an
    angle wraps around at +-pi, its sine and cosine do not) and add a
    200-step limit. RewardSum keeps each episode's return for the curves.
    """
    if task == "point-mass":
        return rl_envs.TransformedEnv(make_point_mass(max_steps=50, seed=seed), rl_envs.RewardSum())
    if task == "pendulum":
        T = rl_envs.transforms
        return rl_envs.TransformedEnv(
            rl_envs.PendulumEnv(seed=seed),
            rl_envs.Compose(
                T.UnaryTransform(
                    in_keys=["th"], out_keys=["sin"], fn=lambda th: th.sin().unsqueeze(-1)
                ),
                T.UnaryTransform(
                    in_keys=["th"], out_keys=["cos"], fn=lambda th: th.cos().unsqueeze(-1)
                ),
                T.UnsqueezeTransform(-1, in_keys=["thdot"], out_keys=["speed"]),
                # sort=False keeps the listed order; by default CatTensors sorts
                # the keys alphabetically (cos, sin, speed).
                T.CatTensors(
                    in_keys=["sin", "cos", "speed"],
                    out_key="observation",
                    del_keys=False,
                    sort=False,
                ),
                T.StepCounter(max_steps=200),
                T.RewardSum(),
            ),
        )
    raise ValueError(f"unknown task {task!r}; choose point-mass or pendulum")


def make_actor_critic(env: Any, hidden: int = 64, device: Any = "cpu") -> tuple[Any, Any]:
    """A TanhNormal policy and a state-value critic sized from the env's specs."""
    obs = env.observation_spec["observation"].shape[-1]
    act = env.action_spec.shape[-1]
    policy_net = nn.Sequential(
        rl_modules.MLP(
            in_features=obs,
            out_features=2 * act,
            num_cells=[hidden, hidden],
            activation_class=nn.Tanh,
        ),
        # scale_mapping="biased_softplus_1.0": the initial std is about 1, a
        # sensible amount of exploration for actions in [-1, 1].
        rl_modules.NormalParamExtractor(scale_mapping="biased_softplus_1.0"),
    )
    actor = td_modules.ProbabilisticActor(
        td_nn.TensorDictModule(policy_net, in_keys=["observation"], out_keys=["loc", "scale"]),
        in_keys=["loc", "scale"],
        spec=env.action_spec,
        distribution_class=rl_modules.TanhNormal,
        distribution_kwargs={"low": env.action_spec.space.low, "high": env.action_spec.space.high},
        return_log_prob=True,
    ).to(device)
    critic = rl_modules.ValueOperator(
        rl_modules.MLP(
            in_features=obs, out_features=1, num_cells=[hidden, hidden], activation_class=nn.Tanh
        ),
        in_keys=["observation"],
    ).to(device)
    return actor, critic


@demo("The PPO pieces and what flows between them")
def ppo_components(task: str = "point-mass", frames_per_batch: int = 200) -> dict[str, Any]:
    """One collected batch pushed through GAE and the loss, without training.

    Shows the contract between the parts: the collector stores the action's
    log-probability (`action_log_prob`) and the distribution parameters, GAE
    adds `advantage` and `value_target`, and ClipPPOLoss turns a minibatch
    into three loss terms plus diagnostics.
    """
    torch.manual_seed(0)
    env = make_env(task)
    actor, critic = make_actor_critic(env)
    collector = rl_collectors.Collector(
        env,
        actor,
        frames_per_batch=frames_per_batch,
        total_frames=frames_per_batch,
        auto_register_policy_transforms=False,
    )
    batch = next(iter(collector))
    collector.shutdown()
    before = set(batch.keys(True, True))
    gae = value_mod.GAE(gamma=0.99, lmbda=0.95, value_network=critic, average_gae=True)
    with torch.no_grad():
        gae(batch)
    added = sorted(
        ".".join(k) if isinstance(k, tuple) else k for k in set(batch.keys(True, True)) - before
    )
    loss = O.ClipPPOLoss(actor, critic, clip_epsilon=0.2, entropy_coeff=0.01)
    # A slice of the batch stands in for one minibatch of the update loop.
    out = loss(batch[:64])
    return {
        "observation spec": tuple(env.observation_spec["observation"].shape),
        "action spec": f"{type(env.action_spec).__name__} {tuple(env.action_spec.shape)}",
        "collected batch keys": sorted(".".join(k) if isinstance(k, tuple) else k for k in before),
        "GAE adds": added,
        "advantage mean / std (average_gae normalizes)": (
            float(batch["advantage"].mean()),
            float(batch["advantage"].std()),
        ),
        "ClipPPOLoss returns": sorted(out.keys()),
    }


@dataclass
class PPORecord:
    """One PPO iteration (one collected batch and the updates on it)."""

    iteration: int
    frames: int
    episode_return: float  # mean return of the episodes that ended in this batch
    reward: float  # mean per-step reward in the batch
    eval_return: float  # return of a deterministic evaluation episode (nan if skipped)
    loss_objective: float
    loss_critic: float
    loss_entropy: float
    entropy: float
    kl_approx: float
    clip_fraction: float
    grad_norm: float
    lr: float
    seconds: float
    # Positions of a deterministic evaluation rollout (point mass only).
    eval_path: torch.Tensor | None = None
    extras: dict[str, float] = field(default_factory=dict)


@demo(
    "Train PPO live",
    slow=True,
    fast={"total_frames": 1000, "frames_per_batch": 250, "epochs": 2, "eval_every": 2},
)
@stepwise_one_thread
def train_ppo(
    task: str = "point-mass",
    total_frames: int = 20_000,
    frames_per_batch: int = 1000,
    minibatch: int = 100,
    epochs: int = 8,
    lr: float = 3e-4,
    gamma: float = 0.99,
    lmbda: float = 0.95,
    clip_epsilon: float = 0.2,
    entropy_coeff: float = 1e-3,
    max_grad_norm: float = 1.0,
    eval_every: int = 5,
    seed: int = 0,
    writer: SummaryWriter | None = None,
) -> Iterator[PPORecord]:
    """The whole algorithm, one yielded record per collected batch."""
    torch.manual_seed(seed)
    device = pick_device()
    env = make_env(task, seed)
    eval_env = make_env(task, seed + 1000)
    actor, critic = make_actor_critic(env, device=device)
    collector = rl_collectors.Collector(
        env,
        actor,
        frames_per_batch=frames_per_batch,
        total_frames=total_frames,
        # The env runs on the CPU, the networks wherever pick_device chose;
        # the collector moves data between the two.
        env_device="cpu",
        policy_device=device,
        storing_device=device,
        auto_register_policy_transforms=False,
    )
    # A buffer holding exactly one batch, sampled without replacement: an
    # easy way to cut the batch into shuffled minibatches for each epoch.
    buffer = rl_data.ReplayBuffer(
        storage=rb_mod.LazyTensorStorage(frames_per_batch, device=device),
        sampler=rb_mod.SamplerWithoutReplacement(),
        batch_size=minibatch,
    )
    # average_gae=True standardizes the advantages per batch, which keeps
    # the policy gradient scale steady while the returns change.
    gae = value_mod.GAE(gamma=gamma, lmbda=lmbda, value_network=critic, average_gae=True)
    loss_fn = O.ClipPPOLoss(
        actor,
        critic,
        clip_epsilon=clip_epsilon,
        entropy_coeff=entropy_coeff,
        critic_coeff=1.0,
        loss_critic_type="smooth_l1",
    )
    optimizer = torch.optim.Adam(loss_fn.parameters(), lr=lr)
    iterations = max(1, total_frames // frames_per_batch)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, iterations, 0.0)
    start = time.perf_counter()
    frames = 0
    for i, batch in enumerate(collector):
        frames += batch.numel()
        sums: dict[str, float] = {}
        count, norm = 0, 0.0
        for _ in range(epochs):
            # Advantages are recomputed every epoch: the critic changes
            # between epochs, and stale value targets would slow learning.
            with torch.no_grad():
                gae(batch)
            buffer.extend(batch.reshape(-1))
            for _ in range(frames_per_batch // minibatch):
                out = loss_fn(buffer.sample())
                loss = out["loss_objective"] + out["loss_critic"] + out["loss_entropy"]
                optimizer.zero_grad()
                loss.backward()
                norm += float(nn.utils.clip_grad_norm_(loss_fn.parameters(), max_grad_norm))
                optimizer.step()
                count += 1
                for key in (
                    "loss_objective",
                    "loss_critic",
                    "loss_entropy",
                    "entropy",
                    "kl_approx",
                    "clip_fraction",
                ):
                    sums[key] = sums.get(key, 0.0) + float(out[key].detach().mean())
        lr_now = optimizer.param_groups[0]["lr"]
        scheduler.step()
        # The collector shares the actor object, so this is a no-op here; with
        # worker processes it would push the new weights (torchrl/04).
        collector.update_policy_weights_()

        done = batch["next", "done"].squeeze(-1)
        episode_returns = batch["next", "episode_reward"].squeeze(-1)[done]
        eval_return, path = float("nan"), None
        if (i + 1) % eval_every == 0 or i + 1 == iterations:
            eval_return, path = evaluate(actor, eval_env, task)
        record = PPORecord(
            iteration=i + 1,
            frames=frames,
            episode_return=float(episode_returns.mean()) if len(episode_returns) else float("nan"),
            reward=float(batch["next", "reward"].mean()),
            eval_return=eval_return,
            loss_objective=sums["loss_objective"] / count,
            loss_critic=sums["loss_critic"] / count,
            loss_entropy=sums["loss_entropy"] / count,
            entropy=sums["entropy"] / count,
            kl_approx=sums["kl_approx"] / count,
            clip_fraction=sums["clip_fraction"] / count,
            grad_norm=norm / count,
            lr=lr_now,
            seconds=time.perf_counter() - start,
            eval_path=path,
        )
        if writer is not None:
            for name in (
                "episode_return",
                "reward",
                "loss_objective",
                "loss_critic",
                "entropy",
                "kl_approx",
                "clip_fraction",
                "grad_norm",
                "lr",
            ):
                writer.add_scalar(f"ppo/{name}", getattr(record, name), frames)
            if eval_return == eval_return:  # not nan
                writer.add_scalar("ppo/eval_return", eval_return, frames)
        yield record
    collector.shutdown()
    if writer is not None:
        writer.flush()


@torch.no_grad()
def evaluate(actor: Any, env: Any, task: str) -> tuple[float, torch.Tensor | None]:
    """Return of one deterministic episode, and its path for the point mass.

    DETERMINISTIC exploration takes the distribution's deterministic sample
    (for TanhNormal: tanh of the mean), so evaluation measures the policy
    without exploration noise.
    """
    steps = 50 if task == "point-mass" else 200
    with rl_envs.set_exploration_type(rl_envs.ExplorationType.DETERMINISTIC):
        data = env.rollout(steps, actor, break_when_any_done=True)
    path = data["next", "position"].cpu() if task == "point-mass" else None
    return float(data["next", "reward"].sum()), path


def summarize(records: list[PPORecord]) -> dict[str, Any]:
    """The numbers worth reading after a run."""
    if not records:
        return {}
    evals = [r.eval_return for r in records if r.eval_return == r.eval_return]
    returns = [r.episode_return for r in records if r.episode_return == r.episode_return]
    return {
        "iterations": len(records),
        "frames": records[-1].frames,
        "first / last training episode return": (returns[0], returns[-1]) if returns else None,
        "first / last evaluation return": (evals[0], evals[-1]) if evals else None,
        "final entropy": records[-1].entropy,
        "seconds": records[-1].seconds,
    }
