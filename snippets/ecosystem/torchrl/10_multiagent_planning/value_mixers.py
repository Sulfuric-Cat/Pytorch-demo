"""QMIX and VDN mixers with QMixerLoss

From torch-tour torchrl/10, Multi-agent, planning and model-based tools. Runs on its own; needs tensordict, torch, torchrl.

Generated from src/torch_tour/ecosystem/torchrl/t10_multiagent_planning.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import tensordict.nn as td_nn
import torch
import torchrl.data as rl_data
import torchrl.envs as rl_envs
import torchrl.modules as rl_modules
import torchrl.objectives as O
import torchrl.objectives.multiagent as marl_losses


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


def value_mixers(n_agents: int = 3, steps: int = 64, seed: int = 0) -> dict[str, Any]:
    """Value decomposition: one Q per agent, mixed into a team Q.

    VDN sums the agents' chosen Q-values; QMIX mixes them with weights
    generated from the global state and kept non-negative, so the team Q is
    monotonic in every agent's Q and each agent can act greedily on its own.
    QMixerLoss trains the whole stack from the team reward.
    """
    torch.manual_seed(seed)
    env = make_gather(n_agents=n_agents, seed=seed)
    local = td_nn.TensorDictModule(
        rl_modules.MultiAgentMLP(
            n_agent_inputs=4,
            n_agent_outputs=5,
            n_agents=n_agents,
            centralized=False,
            share_params=True,
            depth=1,
            num_cells=32,
        ),
        in_keys=[("agents", "observation")],
        out_keys=[("agents", "action_value")],
    )
    pick = rl_modules.QValueModule(
        action_value_key=("agents", "action_value"),
        out_keys=[
            ("agents", "action"),
            ("agents", "action_value"),
            ("agents", "chosen_action_value"),
        ],
        action_space="categorical",
    )
    qnet = td_nn.TensorDictSequential(local, pick)
    with torch.no_grad():
        data = env.rollout(steps, qnet, break_when_any_done=False)
    # The mixers learn from one team reward; every agent got the same one.
    data["next", "reward"] = data["next", "agents", "reward"][..., 0, :]
    results: dict[str, Any] = {}
    mixers = {
        "VDNMixer": rl_modules.VDNMixer(n_agents=n_agents, device="cpu"),
        "QMixer": rl_modules.QMixer(
            state_shape=(2 * n_agents,), mixing_embed_dim=16, n_agents=n_agents, device="cpu"
        ),
    }
    for name, mixer in mixers.items():
        # VDN needs only the agents' Q-values; QMIX also reads the state.
        in_keys = [("agents", "chosen_action_value")] + (["state"] if name == "QMixer" else [])
        mixer_module = td_nn.TensorDictModule(
            mixer, in_keys=in_keys, out_keys=["chosen_action_value"]
        )
        loss = marl_losses.QMixerLoss(
            qnet, mixer_module, action_space="categorical", delay_value=True
        )
        loss.make_value_estimator(O.ValueEstimators.TD0, gamma=0.95)
        O.SoftUpdate(loss, eps=0.99)
        out = loss(qnet(data.clone()))
        out["loss"].backward()
        with torch.no_grad():
            mixed = mixer_module(qnet(data[:4].clone()))
        per_agent = mixed["agents", "chosen_action_value"].squeeze(-1)
        results[name] = {
            "loss": float(out["loss"].detach()),
            "agent Q (first step)": per_agent[0],
            "team Q (first step)": float(mixed["chosen_action_value"][0]),
            "sum of agent Qs": float(per_agent[0].sum()),
            "mixer parameters": sum(p.numel() for p in mixer.parameters()),
        }
    return results


if __name__ == "__main__":
    from pprint import pprint

    pprint(value_mixers())
