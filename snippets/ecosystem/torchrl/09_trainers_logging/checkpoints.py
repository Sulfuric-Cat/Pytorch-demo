"""Checkpoints: save, resume, rotate, stop safely

From torch-tour torchrl/09, Trainers, loggers, recorders and checkpoints. Runs on its own; needs numpy, tensordict, torch, torchrl.

Generated from src/torch_tour/ecosystem/torchrl/t09_trainers_logging.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import random
import signal
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np
import tensordict
import torch
import torchrl.checkpoint as ckpt
import torchrl.data as rl_data
import torchrl.data.replay_buffers as rb_mod
import torchrl.envs as rl_envs
import torchrl.modules as rl_modules
import torchrl.objectives as O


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


def _rng_states() -> tuple[Any, Any, torch.Tensor]:
    return random.getstate(), np.random.get_state(), torch.get_rng_state()  # noqa: NPY002


def _set_rng_states(states: tuple[Any, Any, torch.Tensor]) -> None:
    random.setstate(states[0])
    # GlobalRNGState restores numpy's legacy global generator, so that is
    # the state to put back.
    np.random.set_state(states[1])  # noqa: NPY002
    torch.set_rng_state(states[2])


def checkpoints(seed: int = 0) -> dict[str, Any]:
    """Everything a resumed run needs, and the helpers around it.

    A Checkpoint registers live objects by name and stores each one's state
    (state_dict, or dump for replay buffers) without pickling the objects; it
    never rebuilds an architecture, so a resume first builds the same objects
    and then loads into them. Registering the loss rather than only the
    policy keeps the target network too.
    """
    original_rng = _rng_states()
    try:
        torch.manual_seed(seed)
        env = make_grid_world(size=4)
        qvalue = rl_modules.QValueActor(
            rl_modules.MLP(in_features=16, out_features=4, num_cells=[16]),
            in_keys=["observation"],
            spec=env.action_spec,
        )
        loss = O.DQNLoss(qvalue, action_space=env.action_spec, delay_value=True)
        O.SoftUpdate(loss, eps=0.99)
        optimizer = torch.optim.Adam(loss.parameters(), lr=1e-3)
        buffer = rl_data.TensorDictReplayBuffer(storage=rb_mod.LazyTensorStorage(100))
        buffer.extend(env.rollout(10))
        loss(buffer.sample(8))["loss"].backward()
        optimizer.step()
        result: dict[str, Any] = {}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            checkpoint = ckpt.Checkpoint(
                loss_module=loss,
                optimizer=optimizer,
                replay_buffer=buffer,
                rng=ckpt.GlobalRNGState(),
                run_state={"frames": 10, "best_return": -1.5},
            )
            checkpoint.save(root / "run")
            result["components on disk"] = sorted(
                p.name for p in (root / "run" / "components").iterdir()
            )

            # Resume: build the same objects fresh, then load into them.
            fresh_q = rl_modules.QValueActor(
                rl_modules.MLP(in_features=16, out_features=4, num_cells=[16]),
                in_keys=["observation"],
                spec=env.action_spec,
            )
            fresh_loss = O.DQNLoss(fresh_q, action_space=env.action_spec, delay_value=True)
            O.SoftUpdate(fresh_loss, eps=0.99)
            fresh_opt = torch.optim.Adam(fresh_loss.parameters(), lr=1e-3)
            fresh_buffer = rl_data.TensorDictReplayBuffer(storage=rb_mod.LazyTensorStorage(100))
            restored = ckpt.Checkpoint(
                loss_module=fresh_loss,
                optimizer=fresh_opt,
                replay_buffer=fresh_buffer,
                run_state={},
            ).load(
                root / "run", components={"loss_module", "optimizer", "replay_buffer", "run_state"}
            )
            result["CheckpointLoadResult.loaded"] = sorted(restored.loaded)
            result["CheckpointLoadResult.unrequested"] = sorted(restored.unrequested)
            result["run_state value"] = restored.values["run_state"]
            result["same online weights"] = all(
                torch.equal(a, b)
                for a, b in zip(loss.parameters(), fresh_loss.parameters(), strict=True)
            )
            result["same target weights"] = all(
                torch.equal(a, b)
                for a, b in zip(
                    loss.target_value_network_params.values(True, True),
                    fresh_loss.target_value_network_params.values(True, True),
                    strict=True,
                )
            )
            result["optimizer step restored"] = float(fresh_opt.state_dict()["state"][0]["step"])
            result["replay buffer length"] = len(fresh_buffer)
            result["read_component without objects"] = ckpt.Checkpoint().read_component(
                root / "run", "run_state"
            )

            # Rotation: keep the newest two, plus the best by a metric.
            rotation = ckpt.CheckpointRotation(
                root / "rotation", keep_last=2, keep_best=("score", "max")
            )
            for step, score in [(1, 5.0), (2, 9.0), (3, 1.0), (4, 2.0)]:
                rotation.save(ckpt.Checkpoint(policy=qvalue), step=step, metadata={"score": score})
            result["rotation keeps"] = [p.name for p in rotation.checkpoints()]
            result["rotation best"] = rotation.best().name
            result["resolve_checkpoint_path(rotation dir)"] = ckpt.resolve_checkpoint_path(
                root / "rotation"
            ).name

            # RunCheckpointer: scheduled saves for a hand-written loop.
            runner = ckpt.RunCheckpointer(
                ckpt.Checkpoint(policy=qvalue, run_state={"step": 0}),
                directory=root / "loop",
                interval=10,
            )
            result["RunCheckpointer.save(step) wrote at steps"] = [
                step for step in (5, 10, 15, 20) if runner.save(step) is not None
            ]
            again = ckpt.RunCheckpointer(
                ckpt.Checkpoint(policy=fresh_q, run_state={"step": 0}),
                directory=None,
                interval=10,
                resume_path=root / "loop",
            )
            result["RunCheckpointer.restore()"] = again.restore()
        result["StopOnSignal"] = _stop_on_signal()
        return result
    finally:
        # Loading GlobalRNGState or seeding changes the process-wide random
        # state; put it back so the demo leaves no trace.
        _set_rng_states(original_rng)


def _stop_on_signal() -> str:
    """Raise SIGINT inside StopOnSignal and report that the loop would stop.

    Signal handlers can only be installed from the main thread, so the
    demonstration is skipped when a notebook kernel runs cells elsewhere.
    """
    if threading.current_thread() is not threading.main_thread():
        return "skipped: signal handlers can only be installed from the main thread"
    with ckpt.StopOnSignal() as stop:
        signal.raise_signal(signal.SIGINT)
        # The handler only records the request; the loop checks it between batches.
        requested = stop.requested
    return f"SIGINT turned into stop.requested = {requested} (no KeyboardInterrupt)"


if __name__ == "__main__":
    from pprint import pprint

    pprint(checkpoints())
