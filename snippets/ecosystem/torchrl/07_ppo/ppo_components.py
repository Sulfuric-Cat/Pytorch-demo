"""The PPO pieces and what flows between them

From torch-tour torchrl/07, PPO from start to finish. Runs on its own; needs tensordict, torch, torchrl.

Generated from src/torch_tour/ecosystem/torchrl/t07_ppo.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import tensordict.nn as td_nn
import torch
import torchrl.collectors as rl_collectors
import torchrl.data as rl_data
import torchrl.envs as rl_envs
import torchrl.modules as rl_modules
import torchrl.modules.tensordict_module as td_modules
import torchrl.objectives as O
import torchrl.objectives.value as value_mod
from torch import nn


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(ppo_components())
