"""torchrl/08 · DQN and SAC from start to finish.

Off-policy algorithms keep every transition in a replay buffer and learn from
random samples of it, many times over, which makes them far more sample
efficient than PPO. Their loop is collect a little, store it, take a few
gradient steps on old and new data, and let a slowly moving target network
provide the bootstrap targets. This topic runs it twice: DQN on the grid
world from torchrl/01 (discrete actions, epsilon-greedy exploration) and SAC
on the point mass (continuous actions, entropy-regularized exploration).

Docs: https://docs.pytorch.org/rl/stable/tutorials/coding_dqn.html
      https://docs.pytorch.org/rl/stable/reference/objectives.html
      https://docs.pytorch.org/rl/stable/reference/data.html
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from torch_tour.ecosystem.torchrl.t01_envs_specs import make_grid_world
from torch_tour.ecosystem.torchrl.t07_ppo import (
    evaluate,
    make_actor_critic,
    make_env,
    stepwise_one_thread,
)
from torch_tour.env import optional_import, pick_device
from torch_tour.registry import Api, Topic, demo

tensordict = optional_import("tensordict")
td_nn = optional_import("tensordict.nn")
rl_collectors = optional_import("torchrl.collectors")
rl_data = optional_import("torchrl.data")
rb_mod = optional_import("torchrl.data.replay_buffers")
rl_envs = optional_import("torchrl.envs")
rl_modules = optional_import("torchrl.modules")
td_modules = optional_import("torchrl.modules.tensordict_module")
O = optional_import("torchrl.objectives")  # noqa: E741

TOPIC = Topic(
    id="torchrl/08",
    title="DQN and SAC from start to finish",
    summary=(
        "DQN on the hand-written grid world (QValueActor, EGreedyModule, DQNLoss with "
        "double-DQN option, a target network kept by SoftUpdate or HardUpdate) and SAC on "
        "the point mass (TanhNormal actor, twin Q critics, learned temperature), each with a "
        "Collector, a TensorDictReplayBuffer and live curves; the learned Q-values are drawn "
        "on the grid."
    ),
    requires=("lib:torchrl",),
    apis=(
        Api("torchrl.modules.QValueActor"),
        Api("torchrl.modules.EGreedyModule"),
        Api("torchrl.objectives.DQNLoss"),
        Api("torchrl.objectives.SACLoss"),
        Api("torchrl.objectives.SoftUpdate"),
        Api("torchrl.objectives.HardUpdate"),
        Api("torchrl.objectives.ValueEstimators"),
        Api("torchrl.objectives.LossModule.make_value_estimator"),
        Api("torchrl.data.TensorDictReplayBuffer"),
        Api("torchrl.data.replay_buffers.LazyTensorStorage"),
        Api("torchrl.collectors.Collector"),
        Api("torchrl.envs.transforms.RewardSum"),
        Api("tensordict.nn.TensorDictSequential"),
    ),
    docs=(
        "https://docs.pytorch.org/rl/stable/tutorials/coding_dqn.html",
        "https://docs.pytorch.org/rl/stable/reference/objectives.html",
        "https://arxiv.org/abs/1812.05905",
    ),
)


@dataclass
class OffPolicyRecord:
    """One iteration: a collected batch and the gradient steps that followed."""

    iteration: int
    frames: int
    episode_return: float  # mean return of the episodes that ended in this batch (nan if none)
    episodes: int  # episodes that ended in this batch
    loss: float  # DQN loss, or SAC critic loss
    loss_actor: float  # SAC only (nan for DQN)
    exploration: float  # DQN: epsilon; SAC: temperature alpha
    q_mean: float  # mean predicted Q of the sampled minibatch
    eval_return: float  # one deterministic episode (nan when skipped)
    seconds: float
    # DQN: max Q per cell and greedy action per cell; SAC: evaluation path.
    q_map: torch.Tensor | None = None
    greedy: torch.Tensor | None = None
    eval_path: torch.Tensor | None = None


def _q_grid(qvalue: Any, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Max Q-value and greedy action of every cell, from one batched forward pass."""
    cells = torch.eye(size * size)
    device = next(qvalue.parameters()).device
    with torch.no_grad():
        out = qvalue(tensordict.TensorDict(observation=cells.to(device), batch_size=[size * size]))
    values = out["action_value"].cpu()
    return values.max(-1).values.view(size, size), values.argmax(-1).view(size, size)


@demo(
    "DQN on the grid world",
    slow=True,
    fast={"total_frames": 1200, "init_random_frames": 400, "eval_every": 4},
)
@stepwise_one_thread
def train_dqn(
    size: int = 5,
    total_frames: int = 10_000,
    frames_per_batch: int = 200,
    init_random_frames: int = 1000,
    updates_per_batch: int = 50,
    batch_size: int = 64,
    lr: float = 1e-3,
    gamma: float = 0.95,
    eps_end: float = 0.05,
    target_update: str = "soft",
    double_dqn: bool = False,
    eval_every: int = 10,
    seed: int = 0,
    writer: SummaryWriter | None = None,
) -> Iterator[OffPolicyRecord]:
    """DQN: learn Q(s, a) from replayed transitions, act epsilon-greedily on it."""
    torch.manual_seed(seed)
    device = pick_device()
    env = rl_envs.TransformedEnv(
        make_grid_world(size=size, max_steps=4 * size * size, seed=seed), rl_envs.RewardSum()
    )
    eval_env = make_grid_world(size=size, max_steps=4 * size * size, seed=seed)
    qvalue = rl_modules.QValueActor(
        rl_modules.MLP(in_features=size * size, out_features=4, num_cells=[64, 64]),
        in_keys=["observation"],
        spec=env.action_spec,
    ).to(device)
    # Epsilon decays over the frames collected after the random warm-up.
    egreedy = rl_modules.EGreedyModule(
        spec=env.action_spec,
        eps_init=1.0,
        eps_end=eps_end,
        annealing_num_steps=max(1, (total_frames - init_random_frames) // 2),
    ).to(device)
    policy = td_nn.TensorDictSequential(qvalue, egreedy)
    collector = rl_collectors.Collector(
        env,
        policy,
        frames_per_batch=frames_per_batch,
        total_frames=total_frames,
        init_random_frames=init_random_frames,
        env_device="cpu",
        policy_device=device,
        storing_device=device,
        auto_register_policy_transforms=False,
    )
    buffer = rl_data.TensorDictReplayBuffer(
        storage=rb_mod.LazyTensorStorage(50_000, device=device), batch_size=batch_size
    )
    loss_fn = O.DQNLoss(
        qvalue, action_space=env.action_spec, delay_value=True, double_dqn=double_dqn
    )
    # TD(0) targets r + gamma * max_a' Q_target(s', a') with this gamma.
    loss_fn.make_value_estimator(O.ValueEstimators.TD0, gamma=gamma)
    if target_update == "soft":
        updater = O.SoftUpdate(loss_fn, eps=0.99)
    else:
        updater = O.HardUpdate(loss_fn, value_network_update_interval=200)
    optimizer = torch.optim.Adam(loss_fn.parameters(), lr=lr)
    start, frames = time.perf_counter(), 0
    iterations = max(1, total_frames // frames_per_batch)
    for i, batch in enumerate(collector):
        frames += batch.numel()
        buffer.extend(batch.reshape(-1))
        losses, qs = [], []
        if frames > init_random_frames:
            # step(frames) advances the schedule by the frames just collected.
            egreedy.step(batch.numel())
            for _ in range(updates_per_batch):
                sample = buffer.sample()
                loss = loss_fn(sample)["loss"]
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                # One target update per gradient step, as the updater expects.
                updater.step()
                losses.append(float(loss.detach()))
                qs.append(float(sample["chosen_action_value"].detach().mean()))
        done = batch["next", "done"].squeeze(-1)
        returns = batch["next", "episode_reward"].squeeze(-1)[done]
        eval_return, q_map, greedy = float("nan"), None, None
        if (i + 1) % eval_every == 0 or i + 1 == iterations:
            with (
                rl_envs.set_exploration_type(rl_envs.ExplorationType.DETERMINISTIC),
                torch.no_grad(),
            ):
                eval_return = float(
                    eval_env.rollout(eval_env.max_steps, qvalue)["next", "reward"].sum()
                )
            q_map, greedy = _q_grid(qvalue, size)
        record = OffPolicyRecord(
            iteration=i + 1,
            frames=frames,
            episode_return=float(returns.mean()) if len(returns) else float("nan"),
            episodes=len(returns),
            loss=sum(losses) / len(losses) if losses else float("nan"),
            loss_actor=float("nan"),
            exploration=float(egreedy.eps),
            q_mean=sum(qs) / len(qs) if qs else float("nan"),
            eval_return=eval_return,
            seconds=time.perf_counter() - start,
            q_map=q_map,
            greedy=greedy,
        )
        _log(writer, "dqn", record)
        yield record
    collector.shutdown()


class QNet(nn.Module):
    """Q(s, a) for continuous actions: observation and action side by side into an MLP."""

    def __init__(self, obs: int, act: int, hidden: int = 64) -> None:
        super().__init__()
        self.mlp = rl_modules.MLP(in_features=obs + act, out_features=1, num_cells=[hidden, hidden])

    def forward(self, observation: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([observation, action], -1))


@demo(
    "SAC on the point mass",
    slow=True,
    fast={"total_frames": 1000, "init_random_frames": 500, "eval_every": 4},
)
@stepwise_one_thread
def train_sac(
    task: str = "point-mass",
    total_frames: int = 8_000,
    frames_per_batch: int = 100,
    init_random_frames: int = 1000,
    updates_per_batch: int = 25,
    batch_size: int = 128,
    lr: float = 1e-3,
    alpha_init: float = 0.2,
    gamma: float = 0.99,
    eval_every: int = 10,
    seed: int = 0,
    writer: SummaryWriter | None = None,
) -> Iterator[OffPolicyRecord]:
    """SAC: a stochastic actor maximizing Q plus entropy, with twin critics.

    The temperature alpha is learned so that the policy's entropy stays near
    a target (minus the action dimension by default): exploration shrinks by
    itself as the critics become confident.
    """
    torch.manual_seed(seed)
    device = pick_device()
    env = make_env(task, seed)
    eval_env = make_env(task, seed + 1000)
    obs = env.observation_spec["observation"].shape[-1]
    act = env.action_spec.shape[-1]
    actor, _ = make_actor_critic(env, device=device)
    qvalue = rl_modules.ValueOperator(
        QNet(obs, act), in_keys=["observation", "action"], out_keys=["state_action_value"]
    ).to(device)
    collector = rl_collectors.Collector(
        env,
        actor,
        frames_per_batch=frames_per_batch,
        total_frames=total_frames,
        init_random_frames=init_random_frames,
        env_device="cpu",
        policy_device=device,
        storing_device=device,
        auto_register_policy_transforms=False,
    )
    buffer = rl_data.TensorDictReplayBuffer(
        storage=rb_mod.LazyTensorStorage(100_000, device=device), batch_size=batch_size
    )
    # SACLoss copies the Q network num_qvalue_nets times (independent
    # weights) and uses the minimum of the twin targets against overestimation.
    # alpha_init sets the starting entropy weight; with rewards of about 1
    # per step the default of 1.0 makes the first thousands of steps mostly
    # about entropy.
    loss_fn = O.SACLoss(
        actor, qvalue, num_qvalue_nets=2, action_spec=env.action_spec, alpha_init=alpha_init
    )
    loss_fn.make_value_estimator(O.ValueEstimators.TD0, gamma=gamma)
    updater = O.SoftUpdate(loss_fn, eps=0.995)
    optimizer = torch.optim.Adam(loss_fn.parameters(), lr=lr)
    start, frames = time.perf_counter(), 0
    iterations = max(1, total_frames // frames_per_batch)
    for i, batch in enumerate(collector):
        frames += batch.numel()
        buffer.extend(batch.reshape(-1))
        critic_losses, actor_losses, qs = [], [], []
        if frames >= init_random_frames:
            for _ in range(updates_per_batch):
                out = loss_fn(buffer.sample())
                loss = out["loss_actor"] + out["loss_qvalue"] + out["loss_alpha"]
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                updater.step()
                critic_losses.append(float(out["loss_qvalue"].detach()))
                actor_losses.append(float(out["loss_actor"].detach()))
                # loss_actor is alpha * log_prob - min Q, so -loss_actor is
                # roughly the soft Q value the actor reaches.
                qs.append(-float(out["loss_actor"].detach()))
        done = batch["next", "done"].squeeze(-1)
        returns = batch["next", "episode_reward"].squeeze(-1)[done]
        eval_return, path = float("nan"), None
        if (i + 1) % eval_every == 0 or i + 1 == iterations:
            eval_return, path = evaluate(actor, eval_env, task)
        record = OffPolicyRecord(
            iteration=i + 1,
            frames=frames,
            episode_return=float(returns.mean()) if len(returns) else float("nan"),
            episodes=len(returns),
            loss=sum(critic_losses) / len(critic_losses) if critic_losses else float("nan"),
            loss_actor=sum(actor_losses) / len(actor_losses) if actor_losses else float("nan"),
            exploration=float(loss_fn.log_alpha.detach().exp()),
            q_mean=sum(qs) / len(qs) if qs else float("nan"),
            eval_return=eval_return,
            seconds=time.perf_counter() - start,
            eval_path=path,
        )
        _log(writer, "sac", record)
        yield record
    collector.shutdown()


def _log(writer: SummaryWriter | None, prefix: str, record: OffPolicyRecord) -> None:
    if writer is None:
        return
    for name in ("episode_return", "loss", "loss_actor", "exploration", "q_mean", "eval_return"):
        value = getattr(record, name)
        # TensorBoard draws nan as a gap at best; skip the iterations without a value.
        if value == value:
            writer.add_scalar(f"{prefix}/{name}", value, record.frames)


def summarize(records: list[OffPolicyRecord]) -> dict[str, Any]:
    """The numbers worth reading after a run."""
    if not records:
        return {}
    returns = [r.episode_return for r in records if r.episode_return == r.episode_return]
    evals = [r.eval_return for r in records if r.eval_return == r.eval_return]
    return {
        "frames": records[-1].frames,
        "episodes finished": sum(r.episodes for r in records),
        "first / last training return": (returns[0], returns[-1]) if returns else None,
        "evaluation returns": evals,
        "seconds": records[-1].seconds,
    }
