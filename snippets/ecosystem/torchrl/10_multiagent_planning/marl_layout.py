"""Group maps and the multi-agent data layout

From torch-tour torchrl/10, Multi-agent, planning and model-based tools. Runs on its own; needs tensordict, torch, torchrl.

Generated from src/torch_tour/ecosystem/torchrl/t10_multiagent_planning.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import torch
import torchrl.data as rl_data
import torchrl.envs as rl_envs


def _done_spec(shape: tuple[int, ...]) -> Any:
    """done, terminated and truncated: three bool flags of shape (*batch, 1).

    The trailing 1 is TorchRL's convention for per-step scalars (reward and the
    done flags), so they broadcast against a value network's (*batch, 1) output.
    """
    flag = rl_data.Categorical(2, shape=(*shape, 1), dtype=torch.bool)
    return rl_data.Composite(
        done=flag.clone(), terminated=flag.clone(), truncated=flag.clone(), shape=shape
    )


# Moves of the multi-agent grid: stay, up, right, down, left.
_MOVES = ((0, 0), (-1, 0), (0, 1), (1, 0), (0, -1))


def _make_gather_class() -> type:
    class GatherEnv(rl_envs.EnvBase):
        """n agents on a size x size grid who must all walk to one goal cell.

        Cooperative: every agent receives the team reward (minus the mean
        distance to the goal, plus 1 for each agent standing on it), so an
        agent gains nothing from arriving alone. Agent data lives in the
        "agents" group with shape (n_agents, ...); the global "state" (all
        positions) is what a centralized critic or a QMIX mixer sees.
        """

        def __init__(
            self, n_agents: int = 3, size: int = 5, max_steps: int = 12, seed: int = 0
        ) -> None:
            super().__init__(batch_size=torch.Size([]))
            self.n_agents, self.size, self.max_steps = n_agents, size, max_steps
            self.goal = torch.tensor([size // 2, size // 2])
            n = n_agents
            agents = rl_data.Composite(
                observation=rl_data.Unbounded(shape=(n, 4)),
                position=rl_data.Bounded(0, size - 1, shape=(n, 2), dtype=torch.int64),
                shape=(n,),
            )
            self.observation_spec = rl_data.Composite(
                agents=agents,
                state=rl_data.Unbounded(shape=(2 * n,)),
                step_count=rl_data.Bounded(0, max_steps, shape=(1,), dtype=torch.int64),
            )
            self.state_spec = rl_data.Composite(
                agents=rl_data.Composite(position=agents["position"].clone(), shape=(n,)),
                step_count=self.observation_spec["step_count"].clone(),
            )
            self.action_spec = rl_data.Composite(
                agents=rl_data.Composite(action=rl_data.Categorical(5, shape=(n,)), shape=(n,))
            )
            self.reward_spec = rl_data.Composite(
                agents=rl_data.Composite(reward=rl_data.Unbounded(shape=(n, 1)), shape=(n,))
            )
            # Done flags stay at the root: the episode ends for all agents at once.
            self.done_spec = _done_spec(())
            self.set_seed(seed)

        def _set_seed(self, seed: int | None) -> None:
            self.rng = torch.Generator().manual_seed(int(seed or 0))

        def _observe(self, position: torch.Tensor, step_count: torch.Tensor) -> Any:
            scale = self.size - 1
            goal = (self.goal / scale).expand(self.n_agents, 2)
            obs = torch.cat([position / scale, goal], -1)
            # The agents group gets its own batch size (n_agents,), matching
            # the shape=(n,) of its Composite spec.
            agents = tensordict.TensorDict(
                observation=obs, position=position, batch_size=[self.n_agents]
            )
            return tensordict.TensorDict(
                agents=agents,
                state=(position / scale).flatten(),
                step_count=step_count,
                batch_size=[],
            )

        def _reset(self, td: Any, **kwargs: Any) -> Any:
            position = torch.randint(0, self.size, (self.n_agents, 2), generator=self.rng)
            out = self._observe(position, torch.zeros(1, dtype=torch.int64))
            return out.update(self.full_done_spec.zero())

        def _step(self, td: Any) -> Any:
            moves = torch.tensor(_MOVES)[td["agents", "action"]]
            position = (td["agents", "position"] + moves).clamp(0, self.size - 1)
            distance = (position - self.goal).abs().sum(-1).float()
            team = -distance.mean() / self.size + (distance == 0).float().mean()
            step_count = td["step_count"] + 1
            out = self._observe(position, step_count)
            out["agents", "reward"] = team.expand(self.n_agents, 1).clone()
            truncated = step_count >= self.max_steps
            out["truncated"], out["terminated"] = truncated, torch.zeros_like(truncated)
            out["done"] = truncated
            return out

    return GatherEnv


_GATHER: list[type] = []


def make_gather(**kwargs: Any) -> Any:
    """A GatherEnv instance (the class is built on first use)."""
    if not _GATHER:
        _GATHER.append(_make_gather_class())
    return _GATHER[0](**kwargs)


def marl_layout(n_agents: int = 3) -> dict[str, Any]:
    """How TorchRL arranges agents into groups, and the tensors a step produces.

    Agents with the same specs are stacked in one group, so a single network
    call serves all of them. MarlGroupMapType gives the two standard
    groupings; check_marl_grouping validates a custom one.
    """
    names = [f"agent_{i}" for i in range(n_agents)]
    maps = {kind.name: kind.get_group_map(names) for kind in rl_envs.MarlGroupMapType}
    custom = {"left_team": names[:1], "right_team": names[1:]}
    rl_envs.check_marl_grouping(custom, names)
    try:
        rl_envs.check_marl_grouping({"team": names[:1]}, names)
        error = "accepted"
    except Exception as err:  # a missing agent must be rejected
        error = f"{type(err).__name__}: {err}"
    env = make_gather(n_agents=n_agents)
    rl_envs.check_env_specs(env)
    data = env.rollout(4)
    shapes = {
        ".".join(k) if isinstance(k, tuple) else k: tuple(v.shape)
        for k, v in data.items(True, True)
    }
    return {
        "group maps": maps,
        "custom grouping passes check_marl_grouping": custom,
        "grouping that forgets agents": error[:140],
        "rollout entry shapes (time first)": shapes,
        "action spec": str(env.full_action_spec["agents", "action"]).split("(")[0],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(marl_layout())
