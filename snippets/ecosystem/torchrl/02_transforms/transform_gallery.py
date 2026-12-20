"""A gallery of transforms and what each does to the specs

From torch-tour torchrl/02, Transforms and batched environments. Runs on its own; needs tensordict, torch, torchrl.

Generated from src/torch_tour/ecosystem/torchrl/t02_transforms.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from functools import partial
from typing import Any

import tensordict
import torch
import torchrl.data as rl_data
import torchrl.envs as rl_envs
import torchrl.envs.transforms as T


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


def make_grid_world(**kwargs: Any) -> Any:
    """A GridWorldEnv instance (see `_make_grid_world_class`)."""
    return _env_class("grid")(**kwargs)


def make_point_mass(**kwargs: Any) -> Any:
    """A PointMassEnv instance (see `_make_point_mass_class`)."""
    return _env_class("point")(**kwargs)


def _flat_specs(env: Any) -> dict[str, tuple[tuple[int, ...], str]]:
    """Every leaf of the env's specs as 'group:key' -> (shape, dtype)."""
    out = {}
    for group in ("observation", "reward", "done", "action", "state"):
        spec = getattr(env, f"full_{group}_spec")
        for key, leaf in spec.items(True, True):
            name = ".".join(key) if isinstance(key, tuple) else key
            dtype = str(leaf.dtype).replace("torch.", "") if leaf.dtype is not None else "-"
            out[f"{group}:{name}"] = (tuple(leaf.shape), dtype)
    return out


def _spec_diff(before: dict[str, Any], after: dict[str, Any]) -> str:
    """What a transform did to the specs, in one line."""
    parts = []
    parts += [f"+ {k} {after[k][0]} {after[k][1]}" for k in after if k not in before]
    parts += [f"- {k}" for k in before if k not in after]
    parts += [
        f"~ {k} {before[k][0]} {before[k][1]} -> {after[k][0]} {after[k][1]}"
        for k in after
        if k in before and after[k] != before[k]
    ]
    return "; ".join(parts) or "no spec change (values only)"


def _gallery() -> list[tuple[str, str, Callable[[], Any], Callable[[], Any], str, str]]:
    """(category, name, base env factory, transform factory, key to look at, note)."""
    point = partial(make_point_mass, max_steps=30)
    grid = partial(make_grid_world, max_steps=30)
    unsqueezed = ("obs_2d",)

    def with_2d(t: Any) -> Any:
        # Some transforms need a 2-D observation: make one first.
        return T.Compose(T.UnsqueezeTransform(-2, in_keys=["observation"], out_keys=unsqueezed), t)

    return [
        (
            "observation",
            "CatFrames",
            point,
            lambda: T.CatFrames(N=3, dim=-1, in_keys=["observation"], out_keys=["frames"]),
            "frames",
            "last 3 observations side by side",
        ),
        (
            "observation",
            "CatTensors",
            point,
            lambda: T.CatTensors(
                in_keys=["position", "step_count"], out_key="vector", del_keys=False
            ),
            "vector",
            "",
        ),
        (
            "observation",
            "UnsqueezeTransform",
            point,
            lambda: T.UnsqueezeTransform(-2, in_keys=["observation"], out_keys=["obs_2d"]),
            "obs_2d",
            "",
        ),
        (
            "observation",
            "SqueezeTransform",
            point,
            lambda: with_2d(T.SqueezeTransform(-2, in_keys=["obs_2d"], out_keys=["squeezed"])),
            "squeezed",
            "",
        ),
        (
            "observation",
            "FlattenObservation",
            point,
            lambda: with_2d(T.FlattenObservation(-2, -1, in_keys=["obs_2d"], out_keys=["flat"])),
            "flat",
            "",
        ),
        (
            "observation",
            "PermuteTransform",
            point,
            lambda: with_2d(
                T.PermuteTransform((-1, -2), in_keys=["obs_2d"], out_keys=["permuted"])
            ),
            "permuted",
            "",
        ),
        (
            "observation",
            "RenameTransform",
            point,
            lambda: T.RenameTransform(["observation"], ["obs"], create_copy=True),
            "obs",
            "",
        ),
        (
            "observation",
            "SelectTransform",
            grid,
            lambda: T.SelectTransform("observation", "position", "step_count"),
            "observation",
            "keeps the listed keys (plus reward and done)",
        ),
        (
            "observation",
            "ExcludeTransform",
            grid,
            lambda: T.ExcludeTransform("action_mask"),
            "observation",
            "drops the listed keys",
        ),
        (
            "observation",
            "UnaryTransform",
            point,
            lambda: T.UnaryTransform(
                in_keys=["velocity"], out_keys=["speed"], fn=lambda v: v.norm(dim=-1, keepdim=True)
            ),
            "speed",
            "",
        ),
        (
            "observation",
            "Hash",
            grid,
            lambda: T.Hash(in_keys=["position"], out_keys=["position_hash"]),
            "position_hash",
            "SHA-256 of the entry: a compact key for counting visits",
        ),
        (
            "observation",
            "ClipTransform",
            point,
            lambda: T.ClipTransform(in_keys=["observation"], low=-0.5, high=0.5),
            "observation",
            "values clamped to [-0.5, 0.5]",
        ),
        (
            "observation",
            "DoubleToFloat",
            point,
            lambda: T.DoubleToFloat(),
            "observation",
            "float64 entries become float32 (none here)",
        ),
        (
            "observation",
            "DeviceCastTransform",
            point,
            lambda: T.DeviceCastTransform("cpu"),
            "observation",
            "",
        ),
        (
            "observation",
            "TensorDictPrimer",
            point,
            lambda: T.TensorDictPrimer(hidden=rl_data.Unbounded(shape=(8,))),
            "hidden",
            "adds an entry (e.g. RNN memory) filled at reset",
        ),
        (
            "observation",
            "TimeMaxPool",
            point,
            lambda: T.TimeMaxPool(in_keys=["observation"], T=3),
            "observation",
            "running max over the last T observations",
        ),
        (
            "reward",
            "RewardSum",
            point,
            lambda: T.RewardSum(),
            "episode_reward",
            "return of the episode so far",
        ),
        (
            "reward",
            "RewardScaling",
            point,
            lambda: T.RewardScaling(loc=1.0, scale=0.5),
            "reward",
            "reward * scale + loc",
        ),
        (
            "reward",
            "RewardClipping",
            point,
            lambda: T.RewardClipping(-0.5, 0.0),
            "reward",
            "",
        ),
        (
            "reward",
            "BinarizeReward",
            point,
            lambda: T.BinarizeReward(),
            "reward",
            "",
        ),
        (
            "reward",
            "SignTransform",
            point,
            lambda: T.SignTransform(in_keys=["reward"]),
            "reward",
            "",
        ),
        (
            "reward",
            "LineariseRewards",
            point,
            lambda: T.LineariseRewards(in_keys=["reward"], weights=[2.0]),
            "reward",
            "weighted sum of reward components (multi-objective)",
        ),
        (
            "reward",
            "TargetReturn",
            point,
            lambda: T.TargetReturn(target_return=-10.0),
            "target_return",
            "target return minus the rewards collected (Decision Transformer)",
        ),
        (
            "reward",
            "ExpandAs",
            point,
            lambda: T.ExpandAs("reward", "observation"),
            "reward",
            "reward broadcast to the shape of observation",
        ),
        (
            "episode",
            "StepCounter",
            point,
            lambda: T.StepCounter(max_steps=5, step_count_key="steps"),
            "steps",
            "max_steps=5 sets truncated after 5 steps",
        ),
        (
            "episode",
            "InitTracker",
            point,
            lambda: T.InitTracker(),
            "is_init",
            "",
        ),
        (
            "episode",
            "TrajCounter",
            point,
            lambda: T.TrajCounter(),
            "traj_count",
            "",
        ),
        (
            "episode",
            "Timer",
            point,
            lambda: T.Timer(),
            "time_step",
            "seconds spent in step, policy and reset",
        ),
        (
            "episode",
            "NoopResetEnv",
            point,
            lambda: T.NoopResetEnv(noops=3),
            "step_count",
            "a random number (< noops) of random steps after each reset",
        ),
        (
            "episode",
            "FrameSkipTransform",
            point,
            lambda: T.FrameSkipTransform(frame_skip=2),
            "step_count",
            "repeats _step on the same input: right for stateful simulators, but this "
            "stateless env recomputes one transition (step_count does not advance, "
            "reward doubles)",
        ),
        (
            "episode",
            "TerminateTransform",
            point,
            lambda: T.TerminateTransform(
                lambda td: td["position"].norm(dim=-1, keepdim=True) < 0.3
            ),
            "terminated",
            "terminates when a condition on the data holds",
        ),
        (
            "episode",
            "RandomTruncationTransform",
            point,
            lambda: T.RandomTruncationTransform(4, 6, prob=1.0),
            "truncated",
            "truncates at a random horizon in [4, 6]",
        ),
        (
            "episode",
            "ConditionalSkip",
            point,
            lambda: T.ConditionalSkip(lambda td: td["step_count"] % 2 == 1),
            "step_count",
            "skips the env step when the condition holds",
        ),
        (
            "episode",
            "FiniteTensorDictCheck",
            point,
            lambda: T.FiniteTensorDictCheck(),
            "observation",
            "raises if a NaN or inf appears",
        ),
        (
            "episode",
            "RemoveEmptySpecs",
            point,
            lambda: T.RemoveEmptySpecs(),
            "observation",
            "drops empty Composite entries",
        ),
        (
            "episode",
            "PolicyVersion",
            point,
            lambda: T.PolicyVersion(),
            "policy_version",
            "stamps the policy version on each step",
        ),
        (
            "action",
            "LastAction",
            point,
            lambda: T.LastAction(),
            "last_action",
            "previous action as an observation",
        ),
        (
            "action",
            "ActionScaling",
            point,
            lambda: T.ActionScaling(),
            "action",
            "rescales the policy's action range",
        ),
        (
            "action",
            "ActionDiscretizer",
            point,
            lambda: T.ActionDiscretizer(num_intervals=5),
            "action",
            "continuous action becomes integers (MultiCategorical)",
        ),
        (
            "action",
            "ActionMask",
            grid,
            lambda: T.ActionMask(),
            "action",
            "random actions respect action_mask",
        ),
    ]


def transform_gallery(steps: int = 6, seed: int = 0) -> list[dict[str, Any]]:
    """Each transform appended to a fresh env: spec changes and one output value.

    A transform edits data and specs together, which is why a network built from
    `env.observation_spec` after the transforms always gets the right shapes.
    """
    rows = []
    with torch.random.fork_rng(devices=[]), warnings.catch_warnings():
        torch.manual_seed(seed)
        # Some transforms warn about experimental features; the gallery shows
        # them anyway and lists the warning text instead.
        warnings.simplefilter("ignore")
        for category, name, make_env, make_transform, watch, note in _gallery():
            base = make_env()
            before = _flat_specs(base)
            env = rl_envs.TransformedEnv(base, make_transform())
            after = _flat_specs(env)
            # rollout drives the transforms exactly as a collector would.
            data = env.rollout(steps, break_when_any_done=False)
            last = data[-1]
            value = last.get(("next", watch), None)
            if value is None:
                value = last.get(watch, None)
            rows.append(
                {
                    "category": category,
                    "transform": name,
                    "spec changes": _spec_diff(before, after),
                    "watched key": watch,
                    "value at the last step": value,
                    "rollout length": len(data),
                    "note": note,
                }
            )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(transform_gallery())
