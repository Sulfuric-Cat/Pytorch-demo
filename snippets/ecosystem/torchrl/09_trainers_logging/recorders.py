"""Recorders on synthetic pixels

From torch-tour torchrl/09, Trainers, loggers, recorders and checkpoints. Runs on its own; needs tensordict, torch, torchrl.

Generated from src/torch_tour/ecosystem/torchrl/t09_trainers_logging.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import tensordict
import torch
import torchrl.data as rl_data
import torchrl.envs as rl_envs
import torchrl.envs.transforms as T
import torchrl.record as record
import torchrl.record.loggers as loggers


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


def _make_render_class() -> type:
    class RenderPoint(T.Transform):
        """A transform written from scratch: draw the point mass into an RGB image.

        `_apply_transform` maps one input entry to one output entry (it is
        called for every in_key / out_key pair on step and reset), and
        `transform_observation_spec` declares the new entry so that
        check_env_specs, networks and buffers know it exists.
        """

        def __init__(self, size: int = 32) -> None:
            super().__init__(in_keys=["position"], out_keys=["pixels"])
            self.size = size

        def _apply_transform(self, position: torch.Tensor) -> torch.Tensor:
            grid = torch.linspace(-2.0, 2.0, self.size)
            ys, xs = torch.meshgrid(-grid, grid, indexing="ij")
            x, y = position[..., 0, None, None], position[..., 1, None, None]
            blob = torch.exp(-((xs - x) ** 2 + (ys - y) ** 2) / 0.05)
            ring = ((xs**2 + ys**2).sqrt() - 0.5).abs().lt(0.06).float().expand_as(blob)
            rgb = torch.stack([blob, 0.6 * ring, 0.15 + 0.0 * blob], -1)
            # Like a real camera: uint8, height x width x channels.
            return (rgb.clamp(0, 1) * 255).to(torch.uint8)

        def _reset(self, tensordict: Any, tensordict_reset: Any) -> Any:
            # Transforms see reset outputs through _reset, not _call; without
            # this the first observation of every episode would lack pixels.
            return self._call(tensordict_reset)

        def transform_observation_spec(self, observation_spec: Any) -> Any:
            shape = (*observation_spec.shape, self.size, self.size, 3)
            observation_spec["pixels"] = rl_data.Bounded(0, 255, shape=shape, dtype=torch.uint8)
            return observation_spec

    return RenderPoint


_RENDER: list[type] = []


def render_point(size: int = 32) -> Any:
    """A RenderPoint transform (the class is built on first use)."""
    if not _RENDER:
        _RENDER.append(_make_render_class())
    return _RENDER[0](size)


def recorders(steps: int = 12, size: int = 32, seed: int = 0) -> dict[str, Any]:
    """Render, record and dump a rollout without any simulator package.

    PixelRenderTransform calls a render method of the env (here a drawing
    function attached to the point mass, receiving the TensorDict because the
    env is stateless); VideoRecorder collects the frames and hands them to a
    logger on `dump()`; TensorDictRecorder saves selected entries of every
    k-th step. CSVLogger with video_format="pt" stores videos as tensors, so
    no video encoder is needed.
    """
    painter = render_point(size)
    base = make_point_mass(max_steps=50, seed=seed)
    # Attach a renderer; PixelRenderTransform looks it up by name.
    base.draw = lambda td: painter._apply_transform(td["position"])
    with tempfile.TemporaryDirectory() as folder:
        logger = loggers.CSVLogger(exp_name="video", log_dir=folder, video_format="pt")
        video = record.VideoRecorder(logger, tag="rollout", in_keys=["pixels"])
        saver = record.TensorDictRecorder(
            out_file_base=str(Path(folder) / "steps"), skip=2, in_keys=["position"]
        )
        env = rl_envs.TransformedEnv(
            base,
            rl_envs.Compose(
                record.PixelRenderTransform(
                    out_keys=["pixels"], render_method="draw", pass_tensordict=True
                ),
                video,
                saver,
            ),
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            data = env.rollout(steps)
        video.dump()
        # TorchRL 0.15: TensorDictRecorder.dump() reads `self.tag`, which the
        # constructor never sets, and saves to "<tag>_tensordict.t" relative
        # to the working directory, ignoring out_file_base. Setting the tag
        # to a path inside the temporary folder works around both.
        saver.tag = str(Path(folder) / "rollout")
        saver.dump()
        files = sorted(str(p.relative_to(folder)) for p in Path(folder).rglob("*") if p.is_file())
        video_file = next(Path(folder).rglob("videos/*.pt"))
        frames = torch.load(video_file, weights_only=True)
        saved = torch.load(Path(folder) / "rollout_tensordict.t", weights_only=False)
        saved_shape = tuple(saved.batch_size)
    return {
        "pixels in the rollout": tuple(data["pixels"].shape),
        "files": files,
        "video tensor shape (batch, time, C, H, W)": tuple(frames.shape),
        "video frames": frames[0],
        "TensorDictRecorder saved (every 2nd step)": saved_shape,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(recorders())
