"""torchrl/01 · Specs and environments.

Everything in TorchRL talks through TensorDicts, and specs are the contract that
says which keys a TensorDict holds, with which shapes, dtypes and value ranges.
An environment is a module whose specs describe its inputs (actions, state) and
outputs (observations, rewards, done flags); `reset`, `step` and `rollout` then
move TensorDicts that follow those specs. This topic writes two environments
from scratch, checks them with `check_env_specs`, and reads the layout of the
data they produce, including the "next" nesting and the three done flags.

Docs: https://docs.pytorch.org/rl/stable/reference/envs_api.html
      https://docs.pytorch.org/rl/stable/reference/data.html
      https://docs.pytorch.org/rl/stable/tutorials/pendulum.html
      https://docs.pytorch.org/rl/stable/reference/utils.html
"""

from __future__ import annotations

from typing import Any

import torch

from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

tensordict = optional_import("tensordict")
torchrl = optional_import("torchrl")
rl_data = optional_import("torchrl.data")
rl_envs = optional_import("torchrl.envs")

_SPECS = (
    "Bounded",
    "Unbounded",
    "Categorical",
    "OneHot",
    "Binary",
    "MultiCategorical",
    "MultiOneHot",
    "Composite",
    "NonTensor",
)
_SPEC_METHODS = (
    "rand",
    "is_in",
    "project",
    "encode",
    "zero",
    "one",
    "expand",
    "enumerate",
    "cardinality",
    "clone",
    "to_numpy",
)

TOPIC = Topic(
    id="torchrl/01",
    title="Specs and environments",
    summary=(
        "Every TensorSpec class with rand, is_in, project and encode; a grid world and a "
        "point mass written as EnvBase subclasses and verified with check_env_specs; reset, "
        "step, step_mdp and rollout and the TensorDict they produce (the 'next' nesting and "
        "done / terminated / truncated); the pure-torch built-in environments; EnvCreator "
        "and implement_for."
    ),
    requires=("lib:torchrl",),
    apis=(
        *(Api(f"torchrl.data.{name}") for name in _SPECS),
        Api("torchrl.data.TensorSpec"),
        *(Api(f"torchrl.data.TensorSpec.{name}") for name in _SPEC_METHODS),
        Api("torchrl.data.Composite.keys"),
        Api("torchrl.data.Composite.rand_update"),
        Api("torchrl.data.OneHot.to_categorical"),
        Api("torchrl.data.Categorical.to_one_hot"),
        Api("torchrl.data.Stacked"),
        Api("torchrl.data.UnboundedContinuous"),
        Api("torchrl.data.UnboundedDiscrete"),
        Api("torchrl.data.DEFAULT_DONE_KEYS"),
        Api("torchrl.envs.EnvBase"),
        Api("torchrl.envs.EnvBase.reset"),
        Api("torchrl.envs.EnvBase.step"),
        Api("torchrl.envs.EnvBase.rollout"),
        Api("torchrl.envs.EnvBase.set_seed"),
        Api("torchrl.envs.EnvBase.rand_action"),
        Api("torchrl.envs.EnvBase.rand_step"),
        Api("torchrl.envs.EnvBase.fake_tensordict"),
        Api("torchrl.envs.EnvBase.step_and_maybe_reset"),
        Api("torchrl.envs.EnvBase.maybe_reset"),
        Api("torchrl.envs.EnvBase.specs"),
        Api("torchrl.envs.EnvBase.observation_spec"),
        Api("torchrl.envs.EnvBase.action_spec"),
        Api("torchrl.envs.EnvBase.reward_spec"),
        Api("torchrl.envs.EnvBase.done_spec"),
        Api("torchrl.envs.EnvBase.state_spec"),
        Api("torchrl.envs.EnvBase.full_done_spec"),
        Api("torchrl.envs.EnvBase.full_observation_spec_unbatched"),
        Api("torchrl.envs.EnvBase.done_keys"),
        Api("torchrl.envs.EnvBase.reset_keys"),
        Api("torchrl.envs.EnvBase.observation_keys"),
        Api("torchrl.envs.EnvBase.batch_locked"),
        Api("torchrl.envs.check_env_specs"),
        Api("torchrl.envs.step_mdp"),
        Api("torchrl.envs.terminated_or_truncated"),
        Api("torchrl.envs.make_composite_from_td"),
        Api("torchrl.envs.get_available_libraries"),
        Api("torchrl.envs.PendulumEnv"),
        Api("torchrl.envs.TicTacToeEnv"),
        Api("torchrl.envs.FinancialRegimeEnv"),
        Api("torchrl.envs.EnvCreator"),
        Api("torchrl.envs.EnvCreator.make_variant"),
        Api("torchrl.envs.EnvMetaData"),
        Api("torchrl.implement_for"),
        Api("torchrl.cuda_memory_stats"),
        Api("torchrl.cuda_memory_profile"),
        Api("torchrl.reset_cuda_peak_stats"),
    ),
    docs=(
        "https://docs.pytorch.org/rl/stable/reference/envs_api.html",
        "https://docs.pytorch.org/rl/stable/reference/data.html",
        "https://docs.pytorch.org/rl/stable/tutorials/pendulum.html",
        "https://docs.pytorch.org/rl/stable/reference/utils.html",
        "https://docs.pytorch.org/rl/stable/reference/data_layout.html",
    ),
)


# ---------------------------------------------------------------------------
# Two environments written from scratch. Later TorchRL topics import them.
# ---------------------------------------------------------------------------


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


def _short(value: Any, limit: int = 60) -> str:
    text = str(value.tolist()) if isinstance(value, torch.Tensor) else str(value)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _keys(td: Any) -> list[str]:
    return sorted(".".join(k) if isinstance(k, tuple) else k for k in td.keys(True, True))


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------


@demo("Every TensorSpec class")
def spec_gallery(seed: int = 0) -> list[dict[str, Any]]:
    """One instance of every spec class: what it holds, a random sample and its checks.

    A spec is what an env promises about one entry. Collectors use `rand` for
    random exploration, losses read `shape` and `dtype` to size networks, and
    `is_in` / `project` keep actions legal.
    """
    d = rl_data
    specs = {
        "Bounded": d.Bounded(low=-2.0, high=2.0, shape=(3,)),
        "Bounded (int)": d.Bounded(low=0, high=9, shape=(3,), dtype=torch.int64),
        "Unbounded": d.Unbounded(shape=(3,)),
        "Categorical": d.Categorical(n=4),
        "OneHot": d.OneHot(n=4),
        "Binary": d.Binary(n=4),
        "MultiCategorical": d.MultiCategorical(nvec=[2, 3, 4]),
        "MultiOneHot": d.MultiOneHot(nvec=[2, 3]),
        "Composite": d.Composite(pos=d.Bounded(-1.0, 1.0, shape=(2,)), cell=d.Categorical(9)),
        "NonTensor": d.NonTensor(shape=(), example_data="any python object"),
    }
    rows = []
    # spec.rand() takes no generator argument, so the global seed is the only
    # handle on its randomness; fork_rng restores the global state afterwards.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for name, spec in specs.items():
            sample = spec.rand()
            if isinstance(spec, d.Composite):
                shown = {k: _short(v) for k, v in sample.items()}
            elif isinstance(spec, d.NonTensor):
                shown = sample.data
            else:
                shown = sample
            rows.append(
                {
                    "spec": name,
                    # Bounded and Unbounded construct a subclass that records
                    # whether the domain is continuous or discrete.
                    "class": type(spec).__name__,
                    "shape": str(tuple(spec.shape)),
                    "dtype": str(getattr(spec, "dtype", None)).replace("torch.", ""),
                    "domain": getattr(spec, "domain", "-"),
                    "rand()": _short(shown),
                    "is_in(rand())": bool(spec.is_in(sample)),
                    "zero()": _short(spec.zero()) if name != "NonTensor" else "-",
                }
            )
    return rows


@demo("is_in, project, encode and friends")
def spec_operations(value: float = 3.5) -> dict[str, Any]:
    """The operations that keep data legal and convert between encodings.

    `project` is how a policy's raw output is pulled back inside the action
    space; `encode` turns numpy or Python values (from a simulator) into
    tensors of the right dtype; one-hot and categorical encodings of the same
    discrete action convert into each other.
    """
    d = rl_data
    box = d.Bounded(low=-2.0, high=2.0, shape=(3,))
    raw = torch.tensor([value, -value, 0.5])
    onehot = d.OneHot(n=4)
    categorical = d.Categorical(n=4)
    multi = d.MultiCategorical(nvec=[2, 3, 4])
    composite = d.Composite(
        obs=d.Unbounded(shape=(2,)), nested=d.Composite(cell=d.Categorical(9)), shape=()
    )
    # expand adds leading batch dims, which is how an env with batch_size=(8,)
    # builds its specs from a single-env description.
    batched = composite.expand(8)
    filled = batched.rand()
    # Stacked: specs of different shapes stacked along a new dim (one per agent
    # or per env); the mismatched dim shows as -1.
    stacked = torch.stack([d.Bounded(-1.0, 1.0, shape=(2,)), d.Bounded(-1.0, 1.0, shape=(3,))])
    return {
        "Bounded[-2, 2]: raw": raw,
        "is_in(raw)": bool(box.is_in(raw)),
        "project(raw) (clamps into the box)": box.project(raw),
        "MultiCategorical.project([5, -1, 2]) (clamps each category)": multi.project(
            torch.tensor([5, -1, 2])
        ),
        "Bounded.encode(numpy array) dtype": str(box.encode(raw.numpy()).dtype),
        "OneHot.encode(2)": onehot.encode(2),
        "OneHot.to_categorical(encode(2))": int(onehot.to_categorical(onehot.encode(2))),
        "Categorical.to_one_hot(1)": categorical.to_one_hot(torch.tensor(1)),
        "Categorical.enumerate() (every action)": categorical.enumerate(),
        "Categorical.cardinality()": categorical.cardinality(),
        "MultiCategorical.enumerate().shape": tuple(multi.enumerate().shape),
        "one() of Binary(3)": d.Binary(n=3).one(),
        "Composite keys (nested, leaves only)": [
            ".".join(k) if isinstance(k, tuple) else k for k in composite.keys(True, True)
        ],
        "Composite.expand(8).rand().batch_size": tuple(filled.batch_size),
        "is_in on the whole Composite": bool(batched.is_in(filled)),
        "Composite.rand_update keeps other keys": sorted(
            composite.rand_update(tensordict.TensorDict(extra=torch.ones(1))).keys()
        ),
        "Stacked spec class and shape": f"{type(stacked).__name__} {tuple(stacked.shape)}",
        "Bounded.clone() is a new object": box.clone() is not box,
        "to_numpy(zero()) type": type(box.to_numpy(box.zero())).__name__,
        "Unbounded float / int subclass": (
            f"{type(d.Unbounded(shape=(1,))).__name__} / "
            f"{type(d.Unbounded(shape=(1,), dtype=torch.int64)).__name__}"
        ),
        "UnboundedContinuous is an Unbounded": issubclass(d.UnboundedContinuous, d.Unbounded),
        "UnboundedDiscrete is an Unbounded": issubclass(d.UnboundedDiscrete, d.Unbounded),
        "DEFAULT_DONE_KEYS": list(d.DEFAULT_DONE_KEYS),
        "TensorSpec is the base of all": all(
            isinstance(s, d.TensorSpec) for s in (box, onehot, multi, composite)
        ),
    }


@demo("A grid world written as an EnvBase subclass")
def grid_world_env(
    size: int = 5, episodes: int = 20, max_steps: int = 100, seed: int = 0
) -> dict[str, Any]:
    """Specs, check_env_specs and random-policy rollouts of the hand-written grid world.

    `check_env_specs` runs a short rollout and compares every key, shape and
    dtype against the specs: the first thing to run after writing an env.
    """
    env = make_grid_world(size=size, max_steps=max_steps, seed=seed)
    # check_env_specs raises an AssertionError naming the mismatching keys if
    # the specs and the real data disagree; returning means they agree.
    rl_envs.check_env_specs(env, seed=seed)
    visits = torch.zeros(size, size)
    returns, lengths, reached = [], [], 0
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for _ in range(episodes):
            # Without a policy, rollout samples env.action_spec.rand() each step.
            # break_when_any_done=True stops at the end of the episode.
            traj = env.rollout(env.max_steps, break_when_any_done=True)
            cells = traj["next", "position"]
            visits.index_put_((cells[:, 0], cells[:, 1]), torch.ones(len(cells)), accumulate=True)
            returns.append(float(traj["next", "reward"].sum()))
            lengths.append(len(traj))
            reached += bool(traj["next", "terminated"].any())
    return {
        "visits": visits,
        "walls": env.walls,
        "returns": returns,
        "lengths": lengths,
        "episodes that reached the goal": reached,
        "specs": {
            "observation_spec": {k: type(v).__name__ for k, v in env.observation_spec.items()},
            "action_spec": type(env.action_spec).__name__,
            "reward_spec": type(env.reward_spec).__name__,
            "done_spec keys": list(env.full_done_spec.keys()),
            "state_spec keys": list(env.state_spec.keys()),
            "batch_locked": env.batch_locked,
        },
    }


@demo("reset, step, step_mdp: the TensorDict layout")
def tensordict_layout(seed: int = 0) -> dict[str, Any]:
    """Where everything lands after one step, and how step_mdp moves "next" up a level.

    `step` writes the env's outputs under "next" and leaves the inputs (the
    current observation and the action) at the root, so one TensorDict holds a
    complete transition (s, a, r, s'). `step_mdp` then makes s' the new root
    for the following step.
    """
    env = make_grid_world(seed=seed)
    reset = env.reset()
    reset_keys = _keys(reset)
    reset["action"] = torch.tensor(1)  # move right
    stepped = env.step(reset)
    root = [k for k in _keys(stepped) if not k.startswith("next.")]
    nxt = [k.removeprefix("next.") for k in _keys(stepped) if k.startswith("next.")]
    after = rl_envs.step_mdp(stepped)
    # step_and_maybe_reset is what collectors call: it steps, then resets the
    # sub-envs that are done, and returns both the transition and the root
    # for the next step (auto-reset without losing the final observation).
    transition, next_root = env.step_and_maybe_reset(after.set("action", torch.tensor(2)))
    return {
        "keys after reset()": reset_keys,
        "root keys after step()": root,
        "keys under 'next' after step()": nxt,
        "keys after step_mdp()": _keys(after),
        "'reward' only under next": "reward" not in root and "reward" in nxt,
        "position: root then next": (
            reset["position"].tolist(),
            stepped["next", "position"].tolist(),
        ),
        "step_and_maybe_reset returns": (
            f"{len(_keys(transition))} keys (with next) and {len(_keys(next_root))} (root only)"
        ),
        "fake_tensordict() keys == step keys": _keys(env.fake_tensordict()) == _keys(stepped),
        "env.done_keys": [str(k) for k in env.done_keys],
        "env.reset_keys": [str(k) for k in env.reset_keys],
        "env.observation_keys": [str(k) for k in env.observation_keys],
        "unbatched observation spec shape": tuple(
            env.full_observation_spec_unbatched["observation"].shape
        ),
        "env.specs top-level groups": sorted(env.specs.keys()),
    }


@demo("rollout, done flags and auto-reset")
def rollout_and_done(steps: int = 120, batch: int = 4, seed: int = 0) -> dict[str, Any]:
    """Rollouts of a batched point mass: when they stop and what the flags say.

    With a batch of envs, `break_when_any_done=True` stops all of them at the
    first done; `break_when_any_done=False` resets each finished env and keeps
    going, so one tensor holds several episodes per env laid end to end.
    """
    env = make_point_mass(max_steps=40, batch_size=(batch,), seed=seed)
    rl_envs.check_env_specs(env, seed=seed)

    def push_to_origin(td: Any) -> Any:
        # A hand-written policy: any callable that reads and writes a
        # TensorDict works, no nn.Module required.
        td["action"] = (-1.5 * td["position"] - 1.0 * td["velocity"]).clamp(-1, 1)
        return td

    stopped = env.rollout(steps, push_to_origin, break_when_any_done=True)
    env.set_seed(seed)
    continued = env.rollout(steps, push_to_origin, break_when_any_done=False)
    # set_truncated=True marks the last step of a rollout cut short by
    # max_steps as truncated, so later code does not mistake it for a
    # trajectory that continues.
    env.set_seed(seed)
    cut = env.rollout(10, push_to_origin, set_truncated=True)
    done = continued["next", "done"].squeeze(-1)
    return {
        "paths": continued["next", "observation"][..., :2],
        "done": done,
        "reward": continued["next", "reward"].squeeze(-1),
        "shape with break_when_any_done=True": tuple(stopped.batch_size),
        "shape with break_when_any_done=False": tuple(continued.batch_size),
        "episodes finished per env": done.sum(-1).tolist(),
        "set_truncated=True: last step truncated": cut["next", "truncated"][:, -1]
        .squeeze(-1)
        .tolist(),
        "terminated_or_truncated(next of last step)": bool(
            rl_envs.terminated_or_truncated(continued[:, -1]["next"].clone())
        ),
    }


@demo("Random actions that respect the specs")
def random_actions(seed: int = 0) -> dict[str, Any]:
    """`rand_action`, `rand_step` and `maybe_reset` on the grid world.

    Random actions come from the action spec, so they are always legal; a
    random-policy baseline is the first sanity check for any new task.
    """
    env = make_grid_world(seed=seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        td = env.reset()
        actions = []
        for _ in range(5):
            td = env.rand_step(td)
            actions.append(int(td["action"]))
            td = rl_envs.step_mdp(td)
        env.rand_action(td)
    # maybe_reset resets only where "done" is set; here nothing is done yet,
    # so the TensorDict passes through unchanged.
    unchanged = env.maybe_reset(td.clone())
    return {
        "five random actions": actions,
        "action legal (action_spec.is_in)": bool(env.action_spec.is_in(td["action"])),
        "position after five steps": td["position"].tolist(),
        "maybe_reset kept the position": unchanged["position"].tolist() == td["position"].tolist(),
    }


def _absolute_boards(boards: torch.Tensor, turns: torch.Tensor) -> torch.Tensor:
    """Turn TicTacToeEnv's relative boards into 0 empty, 1 player 0, 2 player 1.

    The env stores the board from the point of view of the player to move:
    -1 is empty, 1 that player's marks, 0 the opponent's. After a move it
    flips 0 and 1, so the marks of the player who just moved (turn t) are the
    0 entries of the next board.
    """
    mover = turns.view(-1, 1, 1)
    own_zero = boards == 0
    player0 = torch.where(mover == 0, own_zero, boards == 1)
    return torch.where(boards == -1, 0, torch.where(player0, 1, 2))


@demo("The pure-torch built-in environments", fast={"steps": 30})
def builtin_envs(steps: int = 100, seed: int = 0) -> dict[str, Any]:
    """PendulumEnv, TicTacToeEnv and FinancialRegimeEnv: no simulator package needed.

    All three are written in plain torch, which also makes them stateless:
    the whole state travels in the TensorDict, so they batch for free.
    """
    out: dict[str, Any] = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        pendulum = rl_envs.PendulumEnv(seed=seed)
        # PendulumEnv never sets done; time limits come from a StepCounter
        # transform (torchrl/02). Without break, rollout runs all steps.
        swing = pendulum.rollout(steps)
        out["pendulum"] = {
            "theta": swing["next", "th"],
            "theta_dot": swing["next", "thdot"],
            "torque": swing["action"].squeeze(-1),
            "reward": swing["next", "reward"].squeeze(-1),
            "keys": _keys(swing["next"]),
        }

        game = rl_envs.TicTacToeEnv()
        play = game.rollout(9, break_when_any_done=True)
        out["tictactoe"] = {
            "boards": _absolute_boards(play["next", "board"], play["turn"].squeeze(-1)),
            "turns": play["turn"].squeeze(-1).tolist(),
            "actions": play["action"].tolist(),
            "rewards": {
                "player0": play["next", "player0", "reward"].squeeze(-1).tolist(),
                "player1": play["next", "player1", "reward"].squeeze(-1).tolist(),
            },
            "legal moves at start (mask)": int(play["mask"][0].sum()),
        }

        market = rl_envs.FinancialRegimeEnv(seed=seed)
        trade = market.rollout(min(steps, 60), break_when_any_done=True)
        out["financial"] = {
            "price": trade["next", "price_history"][:, -1],
            "holding": trade["next", "current_holdings"].squeeze(-1).float(),
            "action": trade["action"].squeeze(-1),
            "reward": trade["next", "reward"].squeeze(-1),
        }
    out["make_composite_from_td(pendulum reset)"] = sorted(
        rl_envs.make_composite_from_td(pendulum.reset()).keys()
    )
    out["get_available_libraries()"] = rl_envs.get_available_libraries()
    return out


@demo("EnvCreator, implement_for and the memory helpers")
def creators_and_utils() -> dict[str, Any]:
    """Helpers around environments: factories, version dispatch and memory stats.

    `EnvCreator` wraps an env factory so it can be shipped to worker processes
    (it pickles with cloudpickle) and records the env's specs once
    (`meta_data`), so ParallelEnv knows the layout before any worker starts.
    `implement_for` picks one of several implementations of a function by the
    installed version of a package; TorchRL uses it to support many gym
    versions with one code base.
    """
    creator = rl_envs.EnvCreator(lambda: make_grid_world(size=4))
    meta = creator.meta_data
    env = creator()
    # make_variant: the same factory with different constructor kwargs.
    variant = creator.make_variant()

    @torchrl.implement_for("torch", None, "2.0")
    def which_torch() -> str:
        return "the implementation for torch < 2.0"

    @torchrl.implement_for("torch", "2.0", None)
    def which_torch() -> str:  # noqa: F811 (implement_for registers both)
        return "the implementation for torch >= 2.0"

    @torchrl.implement_for("no_such_package_for_the_demo", None, None)
    def unavailable() -> str:
        return "never"

    try:
        unavailable()
        missing = "called"
    except ModuleNotFoundError as err:
        missing = f"ModuleNotFoundError: {err}"

    # The CUDA memory helpers are safe to call anywhere: without CUDA they
    # return zeros and do nothing, so training code needs no device checks.
    torchrl.reset_cuda_peak_stats()
    with torchrl.cuda_memory_profile("demo block", log=False) as profile:
        torch.ones(256, 256) @ torch.ones(256, 256)
    return {
        "EnvCreator meta_data type": type(meta).__name__,
        "EnvMetaData is torchrl.envs.EnvMetaData": isinstance(meta, rl_envs.EnvMetaData),
        "meta_data batch_size": tuple(meta.batch_size),
        "meta_data observation keys": sorted(
            meta.specs["output_spec", "full_observation_spec"].keys()
        ),
        "creator() builds": type(env).__name__,
        "make_variant() type": type(variant).__name__,
        "implement_for picked": which_torch(),
        "implement_for with a missing package": missing,
        "cuda_memory_stats()": torchrl.cuda_memory_stats(),
        "cuda_memory_profile stats": profile.stats,
    }
