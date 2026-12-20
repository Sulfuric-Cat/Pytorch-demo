"""Every loss, built and stepped once

From torch-tour torchrl/06, Objectives and value estimators. Runs on its own; needs tensordict, torch, torchrl.

Generated from src/torch_tour/ecosystem/torchrl/t06_objectives.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import functools
import time
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import tensordict
import tensordict.nn as td_nn
import torch
import torchrl.collectors as rl_collectors
import torchrl.data as rl_data
import torchrl.data.replay_buffers as rb_mod
import torchrl.envs as rl_envs
import torchrl.modules as rl_modules
import torchrl.modules.tensordict_module as td_modules
import torchrl.objectives as O
import torchrl.objectives.value as value_mod
from torch import nn
from torch.utils.tensorboard import SummaryWriter


class Unavailable(RuntimeError):
    """A feature cannot run on this machine. `reason` says why, `fix` how to enable it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(reason if not fix else f"{reason} {fix}")
        self.reason = reason
        self.fix = fix


def pick_device(prefer: str | None = None) -> torch.device:
    """Best device for a demo.

    `torch.accelerator` is the device-agnostic API: it reports whichever of
    cuda / mps / xpu / mtia this build and machine support, so the same code
    runs everywhere without an if-chain over backends.
    """
    if prefer and prefer != "auto":
        device = torch.device(prefer)
        if device.type != "cpu" and not _device_usable(device.type):
            raise Unavailable(
                f"Device {prefer!r} is not available on this machine.",
                "Choose 'auto' or 'cpu'.",
            )
        return device
    if torch.accelerator.is_available():
        return torch.accelerator.current_accelerator()  # type: ignore[return-value]
    return torch.device("cpu")


def _device_usable(kind: str) -> bool:
    if kind == "cuda":
        return torch.cuda.is_available()
    if kind == "mps":
        return torch.backends.mps.is_available()
    if kind == "xpu":
        return hasattr(torch, "xpu") and torch.xpu.is_available()
    acc = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else None
    return acc is not None and acc.type == kind


def _done_spec(shape: tuple[int, ...]) -> Any:
    """done, terminated and truncated: three bool flags of shape (*batch, 1).

    The trailing 1 is TorchRL's convention for per-step scalars (reward and the
    done flags), so they broadcast against a value network's (*batch, 1) output.
    """
    flag = rl_data.Categorical(2, shape=(*shape, 1), dtype=torch.bool)
    return rl_data.Composite(
        done=flag.clone(), terminated=flag.clone(), truncated=flag.clone(), shape=shape
    )


def _make_grid_world_class() -> type:
    """Define GridWorldEnv only when torchrl is installed (it subclasses EnvBase)."""

    class GridWorldEnv(rl_envs.EnvBase):
        """A size x size grid: start top-left, goal bottom-right, a few walls.

        Actions are 0 up, 1 right, 2 down, 3 left. Each step costs 0.04 and the
        goal pays 1, so the shortest path has the highest return. Moves into a
        wall or the border leave the agent in place, and `action_mask` says which
        moves are useful, so masked policies (torchrl/03) can skip them.
        """

        MOVES = torch.tensor([[-1, 0], [0, 1], [1, 0], [0, -1]])

        def __init__(
            self,
            size: int = 5,
            max_steps: int = 40,
            batch_size: tuple[int, ...] = (),
            seed: int = 0,
        ) -> None:
            super().__init__(batch_size=torch.Size(batch_size))
            self.size, self.max_steps = size, max_steps
            walls = torch.zeros(size, size, dtype=torch.bool)
            if size >= 4:
                # A wall across the middle with a gap on the right, so the
                # shortest path has to detour.
                walls[size // 2, : size - 2] = True
            self.walls = walls
            bs = self.batch_size
            # Observation: a one-hot of the agent's cell (what a Q-network
            # reads), its (row, col) and the step counter (what the env needs).
            self.observation_spec = rl_data.Composite(
                observation=rl_data.OneHot(
                    size * size, shape=(*bs, size * size), dtype=torch.float32
                ),
                position=rl_data.Bounded(0, size - 1, shape=(*bs, 2), dtype=torch.int64),
                action_mask=rl_data.Binary(n=4, shape=(*bs, 4), dtype=torch.bool),
                step_count=rl_data.Bounded(0, max_steps, shape=(*bs, 1), dtype=torch.int64),
                shape=bs,
            )
            # State the env reads back at the next step (it keeps none itself).
            self.state_spec = rl_data.Composite(
                position=self.observation_spec["position"].clone(),
                step_count=self.observation_spec["step_count"].clone(),
                shape=bs,
            )
            self.action_spec = rl_data.Categorical(4, shape=bs)
            self.reward_spec = rl_data.Unbounded(shape=(*bs, 1))
            self.done_spec = _done_spec(tuple(bs))
            self.set_seed(seed)

        def _set_seed(self, seed: int | None) -> None:
            # A private generator: seeding this env never touches torch's
            # global random state, so two envs can be seeded independently.
            self.rng = torch.Generator().manual_seed(int(seed or 0))

        def _observe(self, position: torch.Tensor, step_count: torch.Tensor) -> Any:
            target = position.unsqueeze(-2) + self.MOVES  # (*batch, 4, 2)
            inside = ((target >= 0) & (target < self.size)).all(-1)
            clamped = target.clamp(0, self.size - 1)
            free = ~self.walls[clamped[..., 0], clamped[..., 1]]
            index = position[..., 0] * self.size + position[..., 1]
            return tensordict.TensorDict(
                observation=torch.nn.functional.one_hot(index, self.size**2).float(),
                position=position,
                action_mask=inside & free,
                step_count=step_count,
                batch_size=position.shape[:-1],
            )

        def _reset(self, td: Any, **kwargs: Any) -> Any:
            shape = self.batch_size
            position = torch.zeros(*shape, 2, dtype=torch.int64)
            out = self._observe(position, torch.zeros(*shape, 1, dtype=torch.int64))
            # A reset step is never done: EnvBase checks this unless
            # allow_done_after_reset=True is passed to its constructor.
            return out.update(self.full_done_spec.zero())

        def _step(self, td: Any) -> Any:
            position, action = td["position"], td["action"]
            target = (position + self.MOVES[action]).clamp(0, self.size - 1)
            blocked = self.walls[target[..., 0], target[..., 1]].unsqueeze(-1)
            position = torch.where(blocked, position, target)
            step_count = td["step_count"] + 1
            at_goal = (position == self.size - 1).all(-1, keepdim=True)
            # terminated: the task itself ended (no future reward to bootstrap).
            # truncated: an outside clock stopped the episode (the future still
            # had value). Value estimators treat the two differently.
            terminated = at_goal
            truncated = (step_count >= self.max_steps) & ~terminated
            out = self._observe(position, step_count)
            out["reward"] = torch.where(at_goal, 1.0, -0.04)
            out["terminated"], out["truncated"] = terminated, truncated
            out["done"] = terminated | truncated
            return out

    return GridWorldEnv


def _make_point_mass_class() -> type:
    class PointMassEnv(rl_envs.EnvBase):
        """A point in the plane pushed by a bounded 2-D force toward the origin.

        Continuous actions in [-1, 1]^2, observation (x, y, vx, vy), reward the
        negative distance to the origin. Small, smooth and learnable in a few
        thousand steps, which makes it the default task for PPO and SAC here.

        The env keeps no state of its own: `position` and `velocity` travel in
        the TensorDict as state entries (`state_spec`), and `observation` is
        only computed from them. `_step` must never read the physics back from
        "observation": transforms such as ObservationNorm rewrite that entry
        (torchrl/02), and the dynamics would then run on normalized numbers.
        """

        def __init__(
            self, max_steps: int = 50, batch_size: tuple[int, ...] = (), seed: int = 0
        ) -> None:
            super().__init__(batch_size=torch.Size(batch_size))
            self.max_steps = max_steps
            bs = self.batch_size
            state = rl_data.Composite(
                position=rl_data.Bounded(-2.0, 2.0, shape=(*bs, 2)),
                velocity=rl_data.Unbounded(shape=(*bs, 2)),
                step_count=rl_data.Bounded(0, max_steps, shape=(*bs, 1), dtype=torch.int64),
                shape=bs,
            )
            # The state is observable too (outputs), and it is read back at
            # the next step (inputs): Pendulum's th / thdot follow the same rule.
            self.observation_spec = state.clone().set(
                "observation", rl_data.Unbounded(shape=(*bs, 4))
            )
            self.state_spec = state
            self.action_spec = rl_data.Bounded(-1.0, 1.0, shape=(*bs, 2))
            self.reward_spec = rl_data.Unbounded(shape=(*bs, 1))
            self.done_spec = _done_spec(tuple(bs))
            self.set_seed(seed)

        def _set_seed(self, seed: int | None) -> None:
            self.rng = torch.Generator().manual_seed(int(seed or 0))

        def _state(
            self, position: torch.Tensor, velocity: torch.Tensor, step_count: torch.Tensor
        ) -> Any:
            return tensordict.TensorDict(
                position=position,
                velocity=velocity,
                step_count=step_count,
                observation=torch.cat([position, velocity], -1),
                batch_size=position.shape[:-1],
            )

        def _reset(self, td: Any, **kwargs: Any) -> Any:
            shape = self.batch_size
            position = torch.rand(*shape, 2, generator=self.rng) * 2 - 1
            out = self._state(
                position, torch.zeros(*shape, 2), torch.zeros(*shape, 1, dtype=torch.int64)
            )
            return out.update(self.full_done_spec.zero())

        def _step(self, td: Any) -> Any:
            # Clamp defensively: exploration noise can push an action past the
            # spec's bounds before a policy projects it back.
            force = td["action"].clamp(-1.0, 1.0)
            velocity = 0.8 * td["velocity"] + 0.2 * force
            position = (td["position"] + 0.25 * velocity).clamp(-2.0, 2.0)
            distance = position.norm(dim=-1, keepdim=True)
            step_count = td["step_count"] + 1
            truncated = step_count >= self.max_steps
            terminated = torch.zeros_like(truncated)
            out = self._state(position, velocity, step_count)
            out["reward"] = -distance - 0.05 * force.pow(2).sum(-1, keepdim=True)
            out["terminated"], out["truncated"] = terminated, truncated
            out["done"] = terminated | truncated
            return out

    return PointMassEnv


_CLASSES: dict[str, type] = {}


def _env_class(name: str) -> type:
    # Built on first use so that this module imports without torchrl.
    if name not in _CLASSES:
        _CLASSES[name] = {"grid": _make_grid_world_class, "point": _make_point_mass_class}[name]()
    return _CLASSES[name]


def make_point_mass(**kwargs: Any) -> Any:
    """A PointMassEnv instance (see `_make_point_mass_class`)."""
    return _env_class("point")(**kwargs)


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


_OBS, _ACT, _N = 4, 2, 4  # observation size, continuous action size, discrete actions


def _continuous_spec() -> Any:
    return rl_data.Bounded(-1.0, 1.0, shape=(_ACT,))


def _gaussian_actor() -> Any:
    net = nn.Sequential(
        rl_modules.MLP(in_features=_OBS, out_features=2 * _ACT, num_cells=[32]),
        rl_modules.NormalParamExtractor(),
    )
    return td_modules.ProbabilisticActor(
        td_nn.TensorDictModule(net, in_keys=["observation"], out_keys=["loc", "scale"]),
        in_keys=["loc", "scale"],
        spec=_continuous_spec(),
        distribution_class=rl_modules.TanhNormal,
        return_log_prob=True,
    )


def _deterministic_actor() -> Any:
    return td_modules.Actor(
        nn.Sequential(
            rl_modules.MLP(in_features=_OBS, out_features=_ACT, num_cells=[32]), nn.Tanh()
        ),
        in_keys=["observation"],
        spec=_continuous_spec(),
    )


def _critic() -> Any:
    return rl_modules.ValueOperator(
        rl_modules.MLP(in_features=_OBS, out_features=1, num_cells=[32]), in_keys=["observation"]
    )


class _QNet(nn.Module):
    """Q(s, a): the observation and the action concatenated into one MLP."""

    def __init__(self, outputs: int = 1) -> None:
        super().__init__()
        self.mlp = rl_modules.MLP(in_features=_OBS + _ACT, out_features=outputs, num_cells=[32])

    def forward(self, observation: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([observation, action], -1))


def _qvalue(outputs: int = 1) -> Any:
    # "state_action_value" is the key the actor-critic losses read.
    return rl_modules.ValueOperator(
        _QNet(outputs), in_keys=["observation", "action"], out_keys=["state_action_value"]
    )


def _discrete_spec() -> Any:
    return rl_data.OneHot(_N)


def _qvalue_actor() -> Any:
    return rl_modules.QValueActor(
        rl_modules.MLP(in_features=_OBS, out_features=_N, num_cells=[32]),
        in_keys=["observation"],
        spec=_discrete_spec(),
    )


def _discrete_actor() -> Any:
    return td_modules.ProbabilisticActor(
        td_nn.TensorDictModule(
            rl_modules.MLP(in_features=_OBS, out_features=_N, num_cells=[32]),
            in_keys=["observation"],
            out_keys=["logits"],
        ),
        in_keys=["logits"],
        spec=_discrete_spec(),
        distribution_class=rl_modules.OneHotCategorical,
        return_log_prob=True,
    )


def _action_values(key: str = "action_value") -> Any:
    """One value per discrete action. DiscreteSACLoss reads "action_value",
    DiscreteIQLLoss "state_action_value": the default keys differ per loss."""
    return rl_modules.ValueOperator(
        rl_modules.MLP(in_features=_OBS, out_features=_N, num_cells=[32]),
        in_keys=["observation"],
        out_keys=[key],
    )


def fake_batch(size: int = 32, discrete: bool = False, actor: Any = None, seed: int = 0) -> Any:
    """A batch of transitions shaped like collector output, with random contents.

    On-policy losses compare the current policy with the one that collected
    the data, so when an actor is given it fills in the action and its
    log-probability (and the distribution parameters) the way a collector
    would.
    """
    g = torch.Generator().manual_seed(seed)
    if discrete:
        action = torch.nn.functional.one_hot(torch.randint(_N, (size,), generator=g), _N)
    else:
        action = torch.rand(size, _ACT, generator=g) * 2 - 1
    data = tensordict.TensorDict(
        {
            "observation": torch.randn(size, _OBS, generator=g),
            "action": action,
            ("next", "observation"): torch.randn(size, _OBS, generator=g),
            ("next", "reward"): torch.randn(size, 1, generator=g),
            ("next", "done"): torch.zeros(size, 1, dtype=torch.bool),
            ("next", "terminated"): torch.zeros(size, 1, dtype=torch.bool),
        },
        batch_size=[size],
    )
    if actor is not None:
        with torch.no_grad(), rl_modules_exploration():
            actor(data)
    return data


def rl_modules_exploration() -> Any:
    """Sample actions as a collector would (RANDOM exploration)."""
    from torchrl.envs import ExplorationType, set_exploration_type

    return set_exploration_type(ExplorationType.RANDOM)


def _builders() -> dict[str, tuple[str, Callable[[], tuple[Any, Any]]]]:
    """name -> (family, function returning (loss module, batch))."""

    def on_policy(cls: Any, **kwargs: Any) -> Callable[[], tuple[Any, Any]]:
        def build() -> tuple[Any, Any]:
            actor = _gaussian_actor()
            loss = cls(actor, _critic(), **kwargs)
            # GAE fills "advantage" and "value_target" inside the loss when
            # the batch does not have them yet.
            loss.make_value_estimator(O.ValueEstimators.GAE, gamma=0.99, lmbda=0.95)
            return loss, fake_batch(actor=actor)

        return build

    cont, disc = _continuous_spec, _discrete_spec
    return {
        "DQNLoss": (
            "value-based",
            lambda: (O.DQNLoss(_qvalue_actor(), action_space=disc()), fake_batch(discrete=True)),
        ),
        "DiscreteCQLLoss": (
            "offline",
            lambda: (
                O.DiscreteCQLLoss(_qvalue_actor(), action_space=disc()),
                fake_batch(discrete=True),
            ),
        ),
        "PPOLoss": ("on-policy", on_policy(O.PPOLoss)),
        "ClipPPOLoss": ("on-policy", on_policy(O.ClipPPOLoss)),
        "KLPENPPOLoss": ("on-policy", on_policy(O.KLPENPPOLoss)),
        "A2CLoss": ("on-policy", on_policy(O.A2CLoss)),
        "ReinforceLoss": ("on-policy", on_policy(O.ReinforceLoss)),
        "SACLoss": (
            "off-policy actor-critic",
            lambda: (O.SACLoss(_gaussian_actor(), _qvalue(), action_spec=cont()), fake_batch()),
        ),
        "DiscreteSACLoss": (
            "off-policy actor-critic",
            lambda: (
                O.DiscreteSACLoss(
                    _discrete_actor(), _action_values(), action_space=disc(), num_actions=_N
                ),
                fake_batch(discrete=True),
            ),
        ),
        "DDPGLoss": (
            "off-policy actor-critic",
            lambda: (O.DDPGLoss(_deterministic_actor(), _qvalue()), fake_batch()),
        ),
        "TD3Loss": (
            "off-policy actor-critic",
            lambda: (
                O.TD3Loss(_deterministic_actor(), _qvalue(), action_spec=cont()),
                fake_batch(),
            ),
        ),
        "TD3BCLoss": (
            "offline",
            lambda: (
                O.TD3BCLoss(_deterministic_actor(), _qvalue(), action_spec=cont()),
                fake_batch(),
            ),
        ),
        "REDQLoss": (
            "off-policy actor-critic",
            lambda: (O.REDQLoss(_gaussian_actor(), _qvalue(), action_spec=cont()), fake_batch()),
        ),
        "IQLLoss": (
            "offline",
            lambda: (O.IQLLoss(_gaussian_actor(), _qvalue(), _critic()), fake_batch()),
        ),
        "DiscreteIQLLoss": (
            "offline",
            lambda: (
                O.DiscreteIQLLoss(
                    _discrete_actor(),
                    _action_values("state_action_value"),
                    _critic(),
                    action_space=disc(),
                ),
                fake_batch(discrete=True),
            ),
        ),
        "CQLLoss": (
            "offline",
            lambda: (O.CQLLoss(_gaussian_actor(), _qvalue(), action_spec=cont()), fake_batch()),
        ),
        "CrossQLoss": (
            "off-policy actor-critic",
            lambda: (O.CrossQLoss(_gaussian_actor(), _qvalue(), action_spec=cont()), fake_batch()),
        ),
        # TQC's critics predict 25 quantiles of the return instead of its mean.
        "TQCLoss": (
            "off-policy actor-critic",
            lambda: (O.TQCLoss(_gaussian_actor(), _qvalue(25), action_spec=cont()), fake_batch()),
        ),
        "BCLoss": (
            "imitation",
            lambda: (O.BCLoss(_deterministic_actor(), loss_function="l2"), fake_batch()),
        ),
    }


def loss_gallery(seed: int = 0) -> list[dict[str, Any]]:
    """Build each loss, run one forward and backward pass, and list what it returns.

    Entries starting with "loss" are the terms to sum and backpropagate; the
    rest are diagnostics worth logging (entropy, clip fraction, alpha, TD
    errors). Losses with target networks get a SoftUpdate, the usual pairing.
    """
    torch.manual_seed(seed)
    rows = []
    # One thread: for networks this small, the thread pool's hand-offs cost
    # more than the arithmetic (measured 0.1 s here against 4 s on a busy
    # 4-core machine).
    with one_thread():
        for name, (family, build) in _builders().items():
            rows.append(_step_loss(name, family, build))
    return rows


def _step_loss(name: str, family: str, build: Callable[[], tuple[Any, Any]]) -> dict[str, Any]:
    """Build one loss, run forward and backward once, and describe the result."""
    with warnings.catch_warnings():
        # BCLoss warns about an internal attribute name; harmless here.
        warnings.simplefilter("ignore", UserWarning)
        loss, data = build()
    target = "-"
    try:
        # Losses that keep target copies need an updater; the others raise.
        O.SoftUpdate(loss, eps=0.995)
        target = "SoftUpdate"
    except RuntimeError:
        pass
    out = loss(data)
    terms = {k: v for k, v in out.items() if k.startswith("loss")}
    total = sum(terms.values())
    total.backward()
    graded = sum(p.grad is not None for p in loss.parameters())
    return {
        "loss": name,
        "family": family,
        "loss terms": ", ".join(sorted(terms)),
        "other outputs": ", ".join(sorted(set(out.keys()) - set(terms))) or "-",
        "sum of loss terms": float(total.detach()),
        "parameters with a gradient": f"{graded} / {sum(1 for _ in loss.parameters())}",
        "target network": target,
        "is a LossModule": isinstance(loss, O.LossModule),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(loss_gallery())
