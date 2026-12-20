"""Value estimators on one trajectory

From torch-tour torchrl/06, Objectives and value estimators. Runs on its own; needs tensordict, torch, torchrl.

Generated from src/torch_tour/ecosystem/torchrl/t06_objectives.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import tensordict.nn as td_nn
import torch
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


def _critic() -> Any:
    return rl_modules.ValueOperator(
        rl_modules.MLP(in_features=_OBS, out_features=1, num_cells=[32]), in_keys=["observation"]
    )


def rl_modules_exploration() -> Any:
    """Sample actions as a collector would (RANDOM exploration)."""
    from torchrl.envs import ExplorationType, set_exploration_type

    return set_exploration_type(ExplorationType.RANDOM)


def _trajectory(steps: int, max_steps: int, seed: int) -> tuple[Any, Any, Any]:
    """One rollout of the point mass, with a value network and an actor."""
    torch.manual_seed(seed)
    actor = _gaussian_actor()
    value = _critic()
    env = make_point_mass(max_steps=max_steps, seed=seed)
    with torch.no_grad(), rl_modules_exploration():
        data = env.rollout(steps, actor, break_when_any_done=False)
    return data, value, actor


def value_estimators(
    gamma: float = 0.9, lmbda: float = 0.9, steps: int = 40, max_steps: int = 15, seed: int = 0
) -> dict[str, Any]:
    """Five ways to turn rewards and value predictions into advantages.

    TD(0) bootstraps after one step (low variance, biased by the critic),
    TD(1) sums the rewards to the end of the episode (unbiased, high
    variance), TD(lambda) and GAE blend all horizons with weight lambda and
    give the same advantages. V-trace adds importance weights so data from an
    older policy can be used. Every estimator writes "advantage" and
    "value_target".
    """
    data, value, actor = _trajectory(steps, max_steps, seed)
    # The vectorized TD(lambda) / GAE kernels raise an IndexError at exactly
    # lambda = 0 in TorchRL 0.15; the step-by-step version handles it.
    vectorized = lmbda > 0
    estimators = {
        "TD(0)": value_mod.TD0Estimator(gamma=gamma, value_network=value),
        "TD(1)": value_mod.TD1Estimator(gamma=gamma, value_network=value),
        f"TD(lambda={lmbda})": value_mod.TDLambdaEstimator(
            gamma=gamma, lmbda=lmbda, value_network=value, vectorized=vectorized
        ),
        f"GAE(lambda={lmbda})": value_mod.GAE(
            gamma=gamma, lmbda=lmbda, value_network=value, vectorized=vectorized
        ),
        "V-trace": value_mod.VTrace(gamma=gamma, value_network=value, actor_network=actor),
    }
    advantages, targets = {}, {}
    for name, estimator in estimators.items():
        with torch.no_grad():
            out = estimator(data.clone())
        advantages[name] = out["advantage"].squeeze(-1)
        targets[name] = out["value_target"].squeeze(-1)
    td_lambda, gae = (advantages[k] for k in advantages if "lambda" in k)
    return {
        "reward": data["next", "reward"].squeeze(-1),
        "done": data["next", "done"].squeeze(-1),
        "advantages": advantages,
        "value targets": targets,
        "TD(lambda) == GAE": bool(torch.allclose(td_lambda, gae, atol=1e-5)),
        "all are ValueEstimatorBase": all(
            isinstance(e, value_mod.ValueEstimatorBase) for e in estimators.values()
        ),
        "ValueEstimators enum": [e.name for e in O.ValueEstimators],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(value_estimators())
