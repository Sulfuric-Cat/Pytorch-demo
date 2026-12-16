"""torchrl/10 · Multi-agent, planning and model-based tools.

Three families of tools beyond single-agent model-free RL. Multi-agent RL
stores every agent's data in a nested "agents" group with an agent dimension,
so networks (MultiAgentMLP), losses (IPPO, MAPPO, QMIX) and advantage
estimators (MultiAgentGAE) treat agents as a batch dimension. Planning uses a
model of the environment (a ModelBasedEnvBase) to search for actions at each
step (CEM, MPPI), and Monte Carlo tree search ranks moves with MCTS scores.
Finally, the building blocks of Dreamer and the Decision Transformer are
constructed and run once.

Docs: https://docs.pytorch.org/rl/stable/tutorials/multiagent_ppo.html
      https://docs.pytorch.org/rl/stable/reference/envs_multiagent.html
      https://docs.pytorch.org/rl/stable/reference/modules.html
      https://docs.pytorch.org/rl/stable/reference/envs_api.html
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

import torch
from torch import nn

from torch_tour.ecosystem.torchrl.t01_envs_specs import _done_spec, make_point_mass
from torch_tour.ecosystem.torchrl.t07_ppo import one_thread, stepwise_one_thread
from torch_tour.env import Unavailable, optional_import
from torch_tour.registry import Api, Topic, demo

tensordict = optional_import("tensordict")
td_nn = optional_import("tensordict.nn")
rl_collectors = optional_import("torchrl.collectors")
rl_data = optional_import("torchrl.data")
rl_envs = optional_import("torchrl.envs")
rl_modules = optional_import("torchrl.modules")
td_modules = optional_import("torchrl.modules.tensordict_module")
mcts = optional_import("torchrl.modules.mcts")
O = optional_import("torchrl.objectives")  # noqa: E741
value_mod = optional_import("torchrl.objectives.value")
marl_losses = optional_import("torchrl.objectives.multiagent")

TOPIC = Topic(
    id="torchrl/10",
    title="Multi-agent, planning and model-based tools",
    summary=(
        "Group maps (MarlGroupMapType, check_marl_grouping); a cooperative multi-agent grid "
        "written as an EnvBase; MultiAgentMLP with shared or separate parameters and "
        "MultiAgentConvNet; IPPO and MAPPO trained briefly with MultiAgentGAE; QMixer and "
        "VDNMixer with QMixerLoss; CEMPlanner and MPPIPlanner on a ModelBasedEnvBase; the MCTS "
        "scores; Dreamer's RSSM, encoder, decoder and actor, and the Decision Transformer "
        "actors built and run once."
    ),
    requires=("lib:torchrl",),
    apis=(
        Api("torchrl.envs.MarlGroupMapType"),
        Api("torchrl.envs.check_marl_grouping"),
        Api("torchrl.modules.MultiAgentMLP"),
        Api("torchrl.modules.MultiAgentConvNet"),
        Api("torchrl.modules.QMixer"),
        Api("torchrl.modules.VDNMixer"),
        Api("torchrl.modules.QValueModule"),
        Api("torchrl.objectives.multiagent.QMixerLoss"),
        Api("torchrl.objectives.multiagent.IPPOLoss"),
        Api("torchrl.objectives.multiagent.MAPPOLoss"),
        Api("torchrl.objectives.value.MultiAgentGAE"),
        Api("torchrl.envs.ModelBasedEnvBase"),
        Api("torchrl.modules.WorldModelWrapper"),
        Api("torchrl.modules.CEMPlanner"),
        Api("torchrl.modules.MPPIPlanner"),
        Api("torchrl.modules.mcts.MCTSScore"),
        Api("torchrl.modules.mcts.MCTSScores"),
        Api("torchrl.modules.mcts.UCBScore"),
        Api("torchrl.modules.mcts.PUCTScore"),
        Api("torchrl.modules.ObsEncoder"),
        Api("torchrl.modules.ObsDecoder"),
        Api("torchrl.modules.RSSMPrior"),
        Api("torchrl.modules.RSSMPosterior"),
        Api("torchrl.modules.DreamerActor"),
        Api("torchrl.modules.DecisionTransformer"),
        Api("torchrl.modules.DTActor"),
        Api("torchrl.modules.OnlineDTActor"),
    ),
    docs=(
        "https://docs.pytorch.org/rl/stable/tutorials/multiagent_ppo.html",
        "https://docs.pytorch.org/rl/stable/tutorials/multiagent_competitive_ddpg.html",
        "https://docs.pytorch.org/rl/stable/reference/modules.html",
        "https://arxiv.org/abs/1803.11485",
    ),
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


@demo("Group maps and the multi-agent data layout")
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


@demo("MultiAgentMLP and MultiAgentConvNet: shared or separate parameters")
def multiagent_networks(n_agents: int = 3, hidden: int = 32) -> list[dict[str, Any]]:
    """Four combinations of `centralized` and `share_params`.

    centralized=True lets each agent's output depend on all agents' inputs
    (a critic seeing everything, as in MAPPO); share_params=True uses one set
    of weights for every agent (homogeneous agents, n times fewer
    parameters). The test below changes agent 0's input only and checks which
    agents' outputs move.
    """
    torch.manual_seed(0)
    # A batch of 8 observations for every agent: (batch, agents, features).
    x = torch.randn(8, n_agents, 4)
    bumped = x.clone()
    bumped[:, 0] += 1.0
    rows = []
    for centralized in (False, True):
        for share in (True, False):
            net = rl_modules.MultiAgentMLP(
                n_agent_inputs=4,
                n_agent_outputs=2,
                n_agents=n_agents,
                centralized=centralized,
                share_params=share,
                depth=2,
                num_cells=hidden,
            )
            with torch.no_grad():
                moved = (net(bumped) - net(x)).abs().amax(dim=(0, 2)) > 1e-6
            rows.append(
                {
                    "network": "MultiAgentMLP",
                    "centralized": centralized,
                    "share_params": share,
                    "output shape": str(tuple(net(x).shape)),
                    "parameters": sum(p.numel() for p in net.parameters()),
                    "agents whose output changed when agent 0's input changed": moved.nonzero()
                    .flatten()
                    .tolist(),
                }
            )
    conv = rl_modules.MultiAgentConvNet(
        n_agents=n_agents,
        centralized=False,
        share_params=True,
        in_features=3,
        num_cells=[8, 8],
        kernel_sizes=3,
        strides=2,
    )
    images = torch.randn(2, n_agents, 3, 16, 16)
    rows.append(
        {
            "network": "MultiAgentConvNet",
            "centralized": False,
            "share_params": True,
            "output shape": str(tuple(conv(images).shape)),
            "parameters": sum(p.numel() for p in conv.parameters()),
            "agents whose output changed when agent 0's input changed": "-",
        }
    )
    return rows


def _marl_policy(env: Any, hidden: int) -> Any:
    """A decentralized categorical policy with shared parameters."""
    net = rl_modules.MultiAgentMLP(
        n_agent_inputs=4,
        n_agent_outputs=5,
        n_agents=env.n_agents,
        centralized=False,
        share_params=True,
        depth=2,
        num_cells=hidden,
    )
    return td_modules.ProbabilisticActor(
        td_nn.TensorDictModule(
            net, in_keys=[("agents", "observation")], out_keys=[("agents", "logits")]
        ),
        in_keys={"logits": ("agents", "logits")},
        out_keys=[("agents", "action")],
        spec=env.full_action_spec["agents", "action"],
        distribution_class=torch.distributions.Categorical,
        return_log_prob=True,
        log_prob_key=("agents", "action_log_prob"),
    )


def _marl_critic(env: Any, centralized: bool, hidden: int) -> Any:
    # MAPPO's critic reads every agent's observation, IPPO's only its own.
    net = rl_modules.MultiAgentMLP(
        n_agent_inputs=4,
        n_agent_outputs=1,
        n_agents=env.n_agents,
        centralized=centralized,
        share_params=True,
        depth=2,
        num_cells=hidden,
    )
    return rl_modules.ValueOperator(
        net, in_keys=[("agents", "observation")], out_keys=[("agents", "state_value")]
    )


@demo("IPPO and MAPPO on the gather task", slow=True, fast={"iterations": 3})
@stepwise_one_thread
def train_marl_ppo(
    algorithm: str = "MAPPO",
    n_agents: int = 3,
    iterations: int = 25,
    frames_per_batch: int = 600,
    epochs: int = 4,
    lr: float = 3e-3,
    hidden: int = 64,
    seed: int = 0,
) -> Iterator[dict[str, float]]:
    """Multi-agent PPO: one shared policy, advantages per agent.

    IPPO trains each agent as if alone (local critic); MAPPO gives the critic
    all observations (centralized training, decentralized execution). Done
    flags live at the root, so before computing advantages they are expanded
    to the agent dimension, as in TorchRL's multi-agent PPO tutorial.
    """
    torch.manual_seed(seed)
    env = make_gather(n_agents=n_agents, seed=seed)
    policy = _marl_policy(env, hidden)
    critic = _marl_critic(env, centralized=algorithm == "MAPPO", hidden=hidden)
    loss_cls = {"IPPO": marl_losses.IPPOLoss, "MAPPO": marl_losses.MAPPOLoss}[algorithm]
    loss = loss_cls(policy, critic, entropy_coeff=0.01)
    agent_keys = {
        "reward": ("agents", "reward"),
        "action": ("agents", "action"),
        "sample_log_prob": ("agents", "action_log_prob"),
        "value": ("agents", "state_value"),
        "done": ("agents", "done"),
        "terminated": ("agents", "terminated"),
    }
    loss.set_keys(**agent_keys)
    gae = value_mod.MultiAgentGAE(gamma=0.95, lmbda=0.9, value_network=critic)
    gae.set_keys(**{k: v for k, v in agent_keys.items() if k not in ("action", "sample_log_prob")})
    optimizer = torch.optim.Adam(loss.parameters(), lr=lr)
    collector = rl_collectors.Collector(
        env,
        policy,
        frames_per_batch=frames_per_batch,
        total_frames=frames_per_batch * iterations,
        auto_register_policy_transforms=False,
    )
    start = time.perf_counter()
    for i, batch in enumerate(collector):
        for key in ("done", "terminated"):
            flag = batch["next", key].unsqueeze(-1).expand(*batch.shape, env.n_agents, 1)
            batch["next", "agents", key] = flag
        team_reward = float(batch["next", "agents", "reward"][..., 0, 0].mean())
        # Full-batch epochs: the batch is small, so no minibatching is needed.
        for _ in range(epochs):
            with torch.no_grad():
                gae(batch)
            out = loss(batch)
            total = out["loss_objective"] + out["loss_critic"] + out["loss_entropy"]
            optimizer.zero_grad()
            total.backward()
            nn.utils.clip_grad_norm_(loss.parameters(), 1.0)
            optimizer.step()
        yield {
            "iteration": i + 1,
            "team reward per step": team_reward,
            "loss_objective": float(out["loss_objective"].detach()),
            "loss_critic": float(out["loss_critic"].detach()),
            "entropy": float(out.get("entropy", torch.tensor(float("nan"))).detach()),
            "seconds": time.perf_counter() - start,
        }
    collector.shutdown()


@demo("QMIX and VDN mixers with QMixerLoss")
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


def _point_mass_dynamics_class() -> tuple[type, type]:
    class Dynamics(nn.Module):
        """The point mass physics of torchrl/01 written as a module (a known model)."""

        def forward(
            self, position: torch.Tensor, velocity: torch.Tensor, action: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            velocity = 0.8 * velocity + 0.2 * action.clamp(-1, 1)
            return (position + 0.25 * velocity).clamp(-2, 2), velocity

    class Reward(nn.Module):
        def forward(self, position: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
            return -position.norm(dim=-1, keepdim=True) - 0.05 * action.pow(2).sum(-1, keepdim=True)

    return Dynamics, Reward


def _make_model_env_class() -> type:
    class PointMassModel(rl_envs.ModelBasedEnvBase):
        """An environment whose step is computed by a world model.

        ModelBasedEnvBase runs `world_model` on (state, action) to get the next
        state and reward, so a planner can imagine thousands of futures in one
        batched call without touching the real environment. Here the world
        model is the exact physics; with a learned model the code is the same.
        """

        def __init__(self, world_model: Any, batch_size: Any = None) -> None:
            super().__init__(world_model, batch_size=batch_size)
            bs = self.batch_size
            state = rl_data.Composite(
                position=rl_data.Unbounded((*bs, 2)), velocity=rl_data.Unbounded((*bs, 2)), shape=bs
            )
            self.state_spec = state.clone()
            self.observation_spec = state
            self.action_spec = rl_data.Bounded(-1.0, 1.0, shape=(*bs, 2))
            self.reward_spec = rl_data.Unbounded((*bs, 1))

        def _reset(self, td: Any) -> Any:
            # Planners start from the real env's state; reset is only a fallback.
            return tensordict.TensorDict(batch_size=self.batch_size).update(
                self.full_observation_spec.zero()
            )

    return PointMassModel


def make_model_env() -> Any:
    """A ModelBasedEnvBase over the point mass, with a WorldModelWrapper inside."""
    dynamics, reward = _point_mass_dynamics_class()
    world_model = rl_modules.WorldModelWrapper(
        td_nn.TensorDictModule(
            dynamics(),
            in_keys=["position", "velocity", "action"],
            out_keys=["position", "velocity"],
        ),
        td_nn.TensorDictModule(reward(), in_keys=["position", "action"], out_keys=["reward"]),
    )
    return _make_model_env_class()(world_model)


@demo("Planning with CEM and MPPI on a model", slow=True, fast={"steps": 10, "candidates": 32})
def planners(
    planner: str = "CEM",
    horizon: int = 10,
    candidates: int = 64,
    optim_steps: int = 5,
    steps: int = 40,
    seed: int = 0,
) -> dict[str, Any]:
    """Choose each action by optimizing imagined rollouts of the model.

    CEM samples action sequences from a Gaussian, keeps the top_k by
    imagined return and refits the Gaussian to them, optim_steps times, then
    executes the first action (model predictive control). MPPI weights all
    candidates by exp(return / temperature) and adds a value estimate at the
    horizon. No training is needed when the model is right.
    """
    model_env = make_model_env()
    if planner == "CEM":
        policy = rl_modules.CEMPlanner(
            model_env,
            planning_horizon=horizon,
            optim_steps=optim_steps,
            num_candidates=candidates,
            top_k=max(2, candidates // 8),
        )
    elif planner == "MPPI":
        value = rl_modules.ValueOperator(nn.Linear(2, 1), in_keys=["position"])
        nn.init.zeros_(value.module.weight)
        nn.init.zeros_(value.module.bias)
        advantage = value_mod.TDLambdaEstimator(gamma=0.99, lmbda=0.95, value_network=value)
        policy = rl_modules.MPPIPlanner(
            model_env,
            advantage,
            temperature=1.0,
            planning_horizon=horizon,
            optim_steps=optim_steps,
            num_candidates=candidates,
            top_k=max(2, candidates // 8),
        )
    else:
        raise ValueError(f"unknown planner {planner!r}; choose CEM or MPPI")
    results, paths = {}, {}
    baselines = {
        planner: policy,
        "zero force": lambda td: td.set("action", torch.zeros(2)),
        "random": None,
    }
    with torch.random.fork_rng(devices=[]), one_thread():
        for name, act in baselines.items():
            torch.manual_seed(seed)
            env = make_point_mass(max_steps=steps, seed=seed)
            start = time.perf_counter()
            with torch.no_grad():
                data = env.rollout(steps, act)
            results[name] = {
                "return": float(data["next", "reward"].sum()),
                "seconds": time.perf_counter() - start,
            }
            paths[name] = data["next", "position"]
    return {
        "results": results,
        "policies": list(paths),
        # (policy, time, xy): one path per policy, all from the same start.
        "paths": torch.stack(list(paths.values())),
        "is a ModelBasedEnvBase": isinstance(model_env, rl_envs.ModelBasedEnvBase),
    }


@demo("MCTS scores")
def mcts_scores(c: float = 1.4) -> dict[str, Any]:
    """Rank the children of a search-tree node.

    Each score trades exploitation (win_count / visits) against an
    exploration bonus. TorchRL's UCBScore uses c * sqrt(N) / (1 + n), not the
    textbook UCB1 term c * sqrt(ln N / n); PUCTScore (AlphaZero) also weights
    the bonus by the policy's prior. MCTSScores lists the built-in scores
    with their default constants.
    """
    # One node with four children: their statistics side by side.
    node = tensordict.TensorDict(
        win_count=torch.tensor([3.0, 5.0, 0.0, 1.0]),
        visits=torch.tensor([5.0, 10.0, 1.0, 2.0]),
        total_visits=torch.tensor(18.0),
        prior_prob=torch.tensor([0.1, 0.2, 0.3, 0.4]),
    )
    ucb = mcts.UCBScore(c=c)(node.clone())["score"]
    puct = mcts.PUCTScore(c=c)(node.clone())["score"]
    return {
        "mean value (win_count / visits)": node["win_count"] / node["visits"],
        "UCBScore": ucb,
        "PUCTScore": puct,
        "UCB picks child": int(ucb.argmax()),
        "PUCT picks child": int(puct.argmax()),
        "both are MCTSScore": all(
            isinstance(s, mcts.MCTSScore) for s in (mcts.UCBScore(c=c), mcts.PUCTScore(c=c))
        ),
        "MCTSScores members": {s.name: str(s.value.func.__name__) for s in mcts.MCTSScores},
    }


@demo("Dreamer's building blocks, run once")
def dreamer_modules(batch: int = 4, image: int = 64) -> dict[str, Any]:
    """The pieces of a Dreamer world model and actor, on random data.

    The RSSM keeps a deterministic belief (a GRU state) and a stochastic state;
    the prior predicts the next state from the action alone (imagination),
    the posterior corrects it with the encoded observation, the decoder
    reconstructs the image and the actor acts from (state, belief). Training
    them is beyond a CPU demo; their shapes are the interface.
    """
    torch.manual_seed(0)
    # Small sizes (state 8, belief 32) keep the demo instant; Dreamer uses
    # about 30 and 200.
    spec = rl_data.Bounded(-1.0, 1.0, shape=(2,))
    prior = rl_modules.RSSMPrior(spec, hidden_dim=32, rnn_hidden_dim=32, state_dim=8, action_dim=2)
    posterior = rl_modules.RSSMPosterior(
        hidden_dim=32, state_dim=8, rnn_hidden_dim=32, obs_embed_dim=256
    )
    encoder = rl_modules.ObsEncoder(channels=8, num_layers=4, in_channels=3)
    decoder = rl_modules.ObsDecoder(channels=8, num_layers=4, latent_dim=8 + 32)
    actor = rl_modules.DreamerActor(out_features=2, depth=2, num_cells=32)
    state, belief, action = torch.zeros(batch, 8), torch.zeros(batch, 32), torch.zeros(batch, 2)
    pixels = torch.rand(batch, 3, image, image)
    with torch.no_grad():
        _, prior_std, prior_state, next_belief = prior(state, belief, action)
        embedding = encoder(pixels)
        _, post_std, post_state = posterior(next_belief, embedding)
        reconstruction = decoder(post_state, next_belief)
        loc, scale = actor(post_state, next_belief)
    return {
        "pixels": tuple(pixels.shape),
        "RSSMPrior -> state, belief": (tuple(prior_state.shape), tuple(next_belief.shape)),
        "ObsEncoder embedding": tuple(embedding.shape),
        "RSSMPosterior -> state": tuple(post_state.shape),
        "ObsDecoder reconstruction": tuple(reconstruction.shape),
        "DreamerActor -> loc, scale": (tuple(loc.shape), tuple(scale.shape)),
        "scales are positive": bool(
            (prior_std > 0).all() and (post_std > 0).all() and (scale > 0).all()
        ),
        "parameters": {
            type(m).__name__: sum(p.numel() for p in m.parameters())
            for m in (prior, posterior, encoder, decoder, actor)
        },
    }


@demo("Decision Transformer actors", requires=("lib:transformers",))
def decision_transformer(context: int = 10) -> dict[str, Any]:
    """Sequence models that act by conditioning on the return to reach.

    DecisionTransformer wraps a small GPT-2 from Hugging Face transformers
    (an extra dependency) over interleaved (return-to-go, state, action)
    tokens; DTActor predicts actions offline, OnlineDTActor a distribution
    for online fine-tuning.
    """
    small = {"n_embd": 32, "n_layer": 1, "n_head": 1, "n_inner": 64}
    try:
        config = rl_modules.DecisionTransformer.DTConfig(**small)
        model = rl_modules.DecisionTransformer(state_dim=4, action_dim=2, config=config)
        dt_actor = rl_modules.DTActor(4, 2, transformer_config=small)
        online = rl_modules.OnlineDTActor(4, 2, transformer_config=small)
    except ImportError as err:
        # The modules import transformers lazily, at construction time.
        raise Unavailable(str(err), "Install transformers.") from err
    obs, act, rtg = (
        torch.randn(1, context, 4),
        torch.randn(1, context, 2),
        torch.randn(1, context, 1),
    )
    with torch.no_grad():
        hidden = model(obs, act, rtg)
    return {
        "hidden states": tuple(hidden.shape),
        "DTActor parameters": sum(p.numel() for p in dt_actor.parameters()),
        "OnlineDTActor parameters": sum(p.numel() for p in online.parameters()),
    }
