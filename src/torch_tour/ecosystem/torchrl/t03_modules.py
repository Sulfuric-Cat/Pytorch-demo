"""torchrl/03 · Modules: actors, values, distributions, exploration.

A TorchRL policy is a TensorDictModule: it reads named entries (the
observation), writes named entries (the action, its log-probability, a value)
and can therefore be chained, swapped and handed to collectors and losses
without glue code. This topic builds the networks (MLP, ConvNet, recurrent
cells, noisy layers), wraps them into deterministic and probabilistic actors,
Q-value actors and critics, samples from the action distributions TorchRL
adds to torch.distributions, and plots how each exploration module anneals.

Docs: https://docs.pytorch.org/rl/stable/reference/modules.html
      https://docs.pytorch.org/rl/stable/tutorials/getting-started-1.html
      https://docs.pytorch.org/rl/stable/reference/data_layout.html
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from torch_tour.ecosystem.torchrl.t01_envs_specs import make_grid_world, make_point_mass
from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

tensordict = optional_import("tensordict")
td_nn = optional_import("tensordict.nn")
rl_envs = optional_import("torchrl.envs")
rl_modules = optional_import("torchrl.modules")
td_modules = optional_import("torchrl.modules.tensordict_module")

_M = "torchrl.modules"
_TDM = "torchrl.modules.tensordict_module"

TOPIC = Topic(
    id="torchrl/03",
    title="Modules: actors, values, distributions, exploration",
    summary=(
        "MLP, ConvNet, DuelingCnnDQNet, NoisyLinear and the recurrent LSTMModule / "
        "GRUModule; Actor, ProbabilisticActor with TanhNormal and NormalParamExtractor, "
        "QValueActor, ValueOperator, ActorValueOperator and ActorCriticWrapper; the "
        "distributions TorchRL adds (TanhNormal, TruncatedNormal, MaskedCategorical, ...); "
        "exploration types and the annealing schedules of EGreedyModule, "
        "AdditiveGaussianModule and OrnsteinUhlenbeckProcessModule."
    ),
    requires=("lib:torchrl",),
    apis=(
        Api(f"{_M}.MLP"),
        Api(f"{_M}.ConvNet"),
        Api(f"{_M}.DuelingCnnDQNet"),
        Api(f"{_M}.NoisyLinear"),
        Api(f"{_M}.NoisyLazyLinear"),
        Api(f"{_M}.reset_noise"),
        Api(f"{_M}.LSTMModule"),
        Api(f"{_M}.LSTMModule.make_tensordict_primer"),
        Api(f"{_M}.GRUModule"),
        Api(f"{_M}.set_recurrent_mode"),
        Api(f"{_TDM}.Actor"),
        Api(f"{_TDM}.ProbabilisticActor"),
        Api(f"{_TDM}.SafeModule"),
        Api(f"{_TDM}.RandomPolicy"),
        Api(f"{_M}.QValueActor"),
        Api(f"{_M}.ValueOperator"),
        Api(f"{_M}.ActorValueOperator"),
        Api(f"{_M}.ActorValueOperator.get_policy_operator"),
        Api(f"{_M}.ActorValueOperator.get_value_operator"),
        Api(f"{_M}.ActorCriticWrapper"),
        Api(f"{_M}.TanhNormal"),
        Api(f"{_M}.TruncatedNormal"),
        Api(f"{_M}.IndependentNormal"),
        Api(f"{_M}.Delta"),
        Api(f"{_M}.TanhDelta"),
        Api(f"{_M}.OneHotCategorical"),
        Api(f"{_M}.MaskedCategorical"),
        Api(f"{_M}.NormalParamExtractor"),
        Api(f"{_M}.EGreedyModule"),
        Api(f"{_M}.EGreedyModule.step"),
        Api(f"{_M}.AdditiveGaussianModule"),
        Api(f"{_M}.OrnsteinUhlenbeckProcessModule"),
        Api("torchrl.envs.set_exploration_type"),
        Api("torchrl.envs.exploration_type"),
        Api("tensordict.nn.TensorDictModule"),
        Api("tensordict.nn.TensorDictSequential"),
    ),
    docs=(
        "https://docs.pytorch.org/rl/stable/reference/modules.html",
        "https://docs.pytorch.org/rl/stable/tutorials/getting-started-1.html",
        "https://docs.pytorch.org/rl/stable/tutorials/getting-started-2.html",
        "https://docs.pytorch.org/tensordict/stable/reference/nn.html",
    ),
)


def _count(module: nn.Module) -> int:
    return sum(
        p.numel() for p in module.parameters() if not isinstance(p, nn.UninitializedParameter)
    )


def _keys(module: Any) -> tuple[list[str], list[str]]:
    def name(k: Any) -> str:
        return ".".join(k) if isinstance(k, tuple) else str(k)

    return [name(k) for k in module.in_keys], [name(k) for k in module.out_keys]


def gaussian_actor(
    spec: Any, in_features: int = 4, hidden: int = 32, in_key: str = "observation"
) -> Any:
    """The standard continuous policy: MLP -> (loc, scale) -> TanhNormal -> action.

    NormalParamExtractor splits the network's 2*d outputs into a loc and a
    positive scale (softplus by default), and TanhNormal squashes samples into
    the action bounds, so the actor can never emit an illegal action.
    """
    net = nn.Sequential(
        rl_modules.MLP(
            in_features=in_features,
            out_features=2 * spec.shape[-1],
            num_cells=[hidden, hidden],
            activation_class=nn.Tanh,
        ),
        rl_modules.NormalParamExtractor(),
    )
    return td_modules.ProbabilisticActor(
        td_nn.TensorDictModule(net, in_keys=[in_key], out_keys=["loc", "scale"]),
        in_keys=["loc", "scale"],
        spec=spec,
        distribution_class=rl_modules.TanhNormal,
        distribution_kwargs={"low": spec.space.low, "high": spec.space.high},
        # Losses such as PPO need the log-probability of the action that was
        # actually taken; storing it at collection time avoids recomputing it.
        return_log_prob=True,
    )


@demo("Networks: MLP, ConvNet, DuelingCnnDQNet, NoisyLinear")
def networks(width: int = 32, depth: int = 2, image: int = 32) -> list[dict[str, Any]]:
    """The building blocks, their output shapes and parameter counts.

    These are plain nn.Modules: they know nothing about TensorDicts until a
    TensorDictModule wraps them. Leaving `in_features` out makes MLP use lazy
    layers that size themselves on the first batch.
    """
    torch.manual_seed(0)
    x = torch.randn(8, 4)
    pixels = torch.randn(8, 3, image, image)
    built = {
        "MLP(in_features=4, out_features=2)": (
            rl_modules.MLP(in_features=4, out_features=2, num_cells=[width] * depth),
            x,
        ),
        "MLP(out_features=2) (lazy)": (
            rl_modules.MLP(out_features=2, depth=depth, num_cells=width),
            x,
        ),
        "ConvNet(num_cells=[16, 32])": (
            rl_modules.ConvNet(num_cells=[16, 32], kernel_sizes=3, strides=2),
            pixels,
        ),
        "DuelingCnnDQNet(out_features=4)": (
            rl_modules.DuelingCnnDQNet(
                out_features=4,
                cnn_kwargs={"num_cells": [16, 32], "kernel_sizes": 3, "strides": 2},
                mlp_kwargs={"num_cells": [width]},
            ),
            pixels,
        ),
        "NoisyLinear(4, 2)": (rl_modules.NoisyLinear(4, 2), x),
        "NoisyLazyLinear(2)": (rl_modules.NoisyLazyLinear(2), x),
    }
    rows = []
    for name, (module, inputs) in built.items():
        lazy_before = any(isinstance(p, nn.UninitializedParameter) for p in module.parameters())
        out = module(inputs)
        rows.append(
            {
                "module": name,
                "input": str(tuple(inputs.shape)),
                "output": str(tuple(out.shape)),
                "parameters": _count(module),
                "lazy until the first call": lazy_before,
                # ConvNet flattens its feature maps, so it can feed an MLP directly.
                "layers": ", ".join(type(m).__name__ for m in module.children())[:90] or "-",
            }
        )
    return rows


@demo("Actors and critics: which keys each module reads and writes")
def actors_and_critics(hidden: int = 32, seed: int = 0) -> list[dict[str, Any]]:
    """Every actor and value operator applied to the same reset TensorDict.

    The columns show the contract between modules: a ProbabilisticActor
    writes `action` and `action_log_prob`, a ValueOperator `state_value`, a
    QValueActor `action_value` and `chosen_action_value`. Losses look for
    exactly these default keys.
    """
    torch.manual_seed(seed)
    point, grid = make_point_mass(seed=seed), make_grid_world(seed=seed)
    modules = {
        "Actor (deterministic)": (
            td_modules.Actor(
                rl_modules.MLP(in_features=4, out_features=2, num_cells=[hidden]),
                in_keys=["observation"],
                spec=point.action_spec,
            ),
            point,
        ),
        "ProbabilisticActor + TanhNormal": (
            gaussian_actor(point.action_spec, hidden=hidden),
            point,
        ),
        "ValueOperator": (
            rl_modules.ValueOperator(
                rl_modules.MLP(in_features=4, out_features=1, num_cells=[hidden]),
                in_keys=["observation"],
            ),
            point,
        ),
        "QValueActor": (
            rl_modules.QValueActor(
                rl_modules.MLP(in_features=25, out_features=4, num_cells=[hidden]),
                in_keys=["observation"],
                spec=grid.action_spec,
            ),
            grid,
        ),
        "SafeModule (projects into spec)": (
            td_modules.SafeModule(
                nn.Linear(4, 2),
                in_keys=["observation"],
                out_keys=["action"],
                spec=point.action_spec,
                safe=True,
            ),
            point,
        ),
        "RandomPolicy": (td_modules.RandomPolicy(point.action_spec), point),
    }
    rows = []
    for name, (module, env) in modules.items():
        # A fresh reset per module, so each row shows only what that module adds.
        td = env.reset()
        before = set(td.keys(True, True))
        out = module(td)
        written = sorted(
            ".".join(k) if isinstance(k, tuple) else k for k in set(out.keys(True, True)) - before
        )
        reads = _keys(module)[0] if hasattr(module, "in_keys") else ["-"]
        rows.append(
            {
                "module": name,
                "reads": ", ".join(reads),
                "writes": ", ".join(written),
                "action": out.get("action", "-"),
            }
        )
    return rows


@demo("Exploration types: random, deterministic, mean, mode")
def exploration_types(seed: int = 0) -> dict[str, Any]:
    """What `set_exploration_type` changes in a probabilistic actor.

    The same actor samples (RANDOM, what collectors use while training) or
    returns a fixed action (DETERMINISTIC, what evaluation uses). Outside
    any context, `exploration_type()` is None and ProbabilisticActor falls
    back to its default interaction type, which is deterministic: calling a
    policy by hand without a context does not explore.
    """
    torch.manual_seed(seed)
    env = make_point_mass(seed=seed)
    actor = gaussian_actor(env.action_spec)
    td = env.reset()
    types = rl_envs.ExplorationType
    out: dict[str, Any] = {"exploration_type() outside any context": rl_envs.exploration_type()}
    # MEAN on TanhNormal, which has no closed-form mean, averages a batch of
    # samples (n_empirical_estimate), so two calls differ slightly.
    with torch.no_grad():
        out["no context: two calls give"] = [actor(td.clone())["action"] for _ in range(2)]
        for kind in (types.RANDOM, types.DETERMINISTIC, types.MEAN, types.MODE):
            with rl_envs.set_exploration_type(kind):
                try:
                    actions = [actor(td.clone())["action"] for _ in range(2)]
                    out[f"{kind.name}: two calls give"] = actions
                except RuntimeError as err:
                    # TanhNormal has no closed-form mode; DETERMINISTIC exists
                    # precisely to give every distribution a fixed choice.
                    out[f"{kind.name}: two calls give"] = f"RuntimeError: {err}"[:120]
                out[f"exploration_type() inside {kind.name}"] = rl_envs.exploration_type().name
    return out


@demo("Distributions TorchRL adds to torch.distributions", fast={"samples": 500})
def distributions(loc: float = 0.8, scale: float = 0.6, samples: int = 4000) -> dict[str, Any]:
    """Samples from the action distributions, with their supports.

    TanhNormal squashes a Normal into (low, high), so its density piles up
    near the bounds when loc or scale is large; TruncatedNormal cuts the
    Normal at the bounds instead. MaskedCategorical gives zero probability to
    masked actions, which is how illegal moves are ruled out.
    """
    torch.manual_seed(0)
    m, s = torch.tensor([loc]), torch.tensor([scale])
    continuous = {
        "Normal (torch)": torch.distributions.Normal(m, s),
        "TanhNormal(low=-1, high=1)": rl_modules.TanhNormal(m, s, low=-1.0, high=1.0),
        "TruncatedNormal(low=-1, high=1)": rl_modules.TruncatedNormal(m, s, low=-1.0, high=1.0),
        "IndependentNormal": rl_modules.IndependentNormal(m, s),
    }
    draws = {name: d.sample((samples,)).flatten() for name, d in continuous.items()}
    logits = torch.tensor([1.0, 0.5, 0.0, -0.5])
    # The mask zeroes action 1 although its logit is the second highest: the
    # mask overrides the network, so a policy can never pick an illegal move.
    mask = torch.tensor([True, False, True, True])
    masked = rl_modules.MaskedCategorical(logits=logits, mask=mask)
    onehot = rl_modules.OneHotCategorical(logits=logits)
    return {
        "samples": draws,
        "TanhNormal deterministic_sample": float(
            continuous["TanhNormal(low=-1, high=1)"].deterministic_sample
        ),
        "Delta(0.5).sample()": float(rl_modules.Delta(torch.tensor([0.5])).sample()),
        "TanhDelta(2.0, low=-1, high=1).sample() = tanh(2)": float(
            rl_modules.TanhDelta(torch.tensor([2.0]), low=-1.0, high=1.0).sample()
        ),
        "MaskedCategorical probs (action 1 masked)": masked.probs,
        "MaskedCategorical sample counts": torch.bincount(masked.sample((samples,)), minlength=4),
        "OneHotCategorical sample": onehot.sample(),
        "IndependentNormal log_prob sums over the action dim": tuple(
            continuous["IndependentNormal"].log_prob(torch.zeros(1)).shape
        ),
    }


@demo("Exploration modules and their schedules", fast={"steps": 60})
def exploration_schedules(steps: int = 300, annealing: int = 200, seed: int = 0) -> dict[str, Any]:
    """How epsilon-greedy, Gaussian and Ornstein-Uhlenbeck noise decay over training.

    Each module holds its schedule as a buffer and moves along it only when
    `.step()` is called, usually once per collected batch, so the schedule is
    counted in calls, not in environment frames.
    """
    torch.manual_seed(seed)
    grid = make_grid_world(seed=seed)
    point = make_point_mass(seed=seed)
    qvalue = rl_modules.QValueActor(
        rl_modules.MLP(in_features=25, out_features=4, num_cells=[16]),
        in_keys=["observation"],
        spec=grid.action_spec,
    )
    egreedy = rl_modules.EGreedyModule(
        spec=grid.action_spec, eps_init=1.0, eps_end=0.05, annealing_num_steps=annealing
    )
    policy = td_nn.TensorDictSequential(qvalue, egreedy)
    gaussian = rl_modules.AdditiveGaussianModule(
        spec=point.action_spec, sigma_init=0.5, sigma_end=0.05, annealing_num_steps=annealing
    )
    # dt=0.05 instead of the default 0.01 makes the OU noise large enough to see.
    ou = rl_modules.OrnsteinUhlenbeckProcessModule(
        spec=point.action_spec, annealing_num_steps=annealing, dt=0.05, sigma=0.3
    )
    eps, random_share, sigma, gauss, ou_eps, ou_noise = [], [], [], [], [], []
    obs = grid.reset()
    greedy = qvalue(obs.clone())["action"]
    zero = tensordict.TensorDict(action=torch.zeros(2), batch_size=[])
    # Exploration modules only add noise in RANDOM mode, as collectors set it.
    with torch.no_grad(), rl_envs.set_exploration_type(rl_envs.ExplorationType.RANDOM):
        for t in range(steps):
            eps.append(float(egreedy.eps))
            picks = torch.stack([policy(obs.clone())["action"] for _ in range(20)])
            random_share.append(float((picks != greedy).float().mean()))
            sigma.append(float(gaussian.sigma))
            gauss.append(float(gaussian(zero.clone())["action"][0]))
            # is_init restarts the OU process: one noise trajectory per episode.
            ou_td = zero.clone().set("is_init", torch.tensor([t % 100 == 0]))
            ou_eps.append(float(ou.eps))
            ou_noise.append(float(ou(ou_td)["action"][0]))
            for module in (egreedy, gaussian, ou):
                module.step()
    return {
        "EGreedyModule eps": eps,
        "share of non-greedy actions": random_share,
        "AdditiveGaussianModule sigma": sigma,
        "Gaussian noise added to action 0": gauss,
        "OrnsteinUhlenbeck eps": ou_eps,
        "OrnsteinUhlenbeck noise (resets every 100 steps)": ou_noise,
    }


@demo("ActorValueOperator: one trunk, two heads")
def shared_trunk(hidden: int = 32, seed: int = 0) -> dict[str, Any]:
    """Actor and critic sharing a feature extractor, as in many PPO setups.

    get_policy_operator and get_value_operator return views that share the
    trunk's parameters (no copy), so the policy can be shipped to a
    collector while the loss trains all three parts together.
    """
    torch.manual_seed(seed)
    env = make_point_mass(seed=seed)
    trunk = td_nn.TensorDictModule(
        rl_modules.MLP(
            in_features=4, out_features=hidden, num_cells=[hidden], activate_last_layer=True
        ),
        in_keys=["observation"],
        out_keys=["hidden"],
    )
    actor = gaussian_actor(env.action_spec, in_features=hidden, hidden=hidden, in_key="hidden")
    critic = rl_modules.ValueOperator(nn.Linear(hidden, 1), in_keys=["hidden"])
    joint = rl_modules.ActorValueOperator(trunk, actor, critic)
    policy, value = joint.get_policy_operator(), joint.get_value_operator()
    td = env.reset()
    out = joint(td.clone())
    # Compare tensor identities, not values: sharing means the very same
    # Parameter objects, so one optimizer step updates both heads' trunk.
    trunk_ids = {id(p) for p in trunk.parameters()}
    wrapped = rl_modules.ActorCriticWrapper(
        gaussian_actor(env.action_spec),
        rl_modules.ValueOperator(nn.Linear(4, 1), in_keys=["observation"]),
    )
    return {
        "joint writes": sorted(set(out.keys()) - set(td.keys())),
        "policy operator type": type(policy).__name__,
        "value operator type": type(value).__name__,
        "parameters: joint / policy / value": (_count(joint), _count(policy), _count(value)),
        "policy shares the trunk tensors": trunk_ids <= {id(p) for p in policy.parameters()},
        "value shares the trunk tensors": trunk_ids <= {id(p) for p in value.parameters()},
        "ActorCriticWrapper (no shared trunk) writes": sorted(
            set(wrapped(td.clone()).keys()) - set(td.keys())
        ),
    }


@demo("Recurrent policies: LSTMModule and GRUModule")
def recurrent_policy(steps: int = 15, max_steps: int = 6, seed: int = 0) -> dict[str, Any]:
    """Memory that the environment carries for the policy.

    The LSTM reads its hidden state from the TensorDict and writes the next
    one under "next", so the state travels with the data like any
    observation. `make_tensordict_primer` adds zero-initialized state entries
    to the env, and InitTracker's `is_init` flag resets them at every new
    episode. On a stored trajectory, `set_recurrent_mode(True)` runs the
    whole sequence at once and gives the same features as stepping.
    """
    torch.manual_seed(seed)
    lstm = rl_modules.LSTMModule(
        input_size=4, hidden_size=8, in_key="observation", out_key="features"
    )
    head = td_nn.TensorDictModule(nn.Linear(8, 2), in_keys=["features"], out_keys=["action"])
    policy = td_nn.TensorDictSequential(lstm, head)
    env = rl_envs.TransformedEnv(
        make_point_mass(max_steps=max_steps, seed=seed),
        rl_envs.Compose(rl_envs.InitTracker(), lstm.make_tensordict_primer()),
    )
    with torch.no_grad():
        data = env.rollout(steps, policy, break_when_any_done=False)
        with rl_modules.set_recurrent_mode(True):
            replay = policy(data.clone())
    # GRUModule is the same idea with one state tensor instead of two (h, c).
    gru = rl_modules.GRUModule(
        input_size=4, hidden_size=8, in_key="observation", out_key="features"
    )
    return {
        "hidden state h (first unit)": data["next", "recurrent_state_h"][:, 0, 0],
        "is_init": data["is_init"].squeeze(-1).float(),
        "LSTMModule in_keys": _keys(lstm)[0],
        "LSTMModule out_keys": _keys(lstm)[1],
        "GRUModule in_keys": _keys(gru)[0],
        "primer adds to the env": [
            k for k in env.observation_spec.keys(True, True) if "recurrent" in k
        ],
        "recurrent mode == step by step": bool(
            torch.allclose(replay["features"], data["features"], atol=1e-5)
        ),
    }


@demo("Noisy layers: exploration learned in the weights")
def noisy_layers(seed: int = 0) -> dict[str, Any]:
    """NoisyLinear adds learnable noise (sigma) to its weights.

    The noise sample is fixed until `reset_noise` is applied (typically after
    each optimizer step), and it is only used when the exploration type is
    RANDOM; under DETERMINISTIC the layer uses its mean weights.
    """
    torch.manual_seed(seed)
    layer = rl_modules.NoisyLinear(4, 2)
    # A constant input makes any change in the output a change in the weights.
    x = torch.ones(1, 4)
    random, deterministic = rl_envs.ExplorationType.RANDOM, rl_envs.ExplorationType.DETERMINISTIC
    with torch.no_grad():
        with rl_envs.set_exploration_type(random):
            first, again = layer(x), layer(x)
            layer.apply(rl_modules.reset_noise)
            resampled = layer(x)
        with rl_envs.set_exploration_type(deterministic):
            mean_only = layer(x)
    return {
        "parameters": [n for n, _ in layer.named_parameters()],
        "noise buffers": [n for n, _ in layer.named_buffers()],
        "RANDOM: same output until reset_noise": bool(torch.equal(first, again)),
        "RANDOM: output after reset_noise differs": not torch.equal(first, resampled),
        "DETERMINISTIC uses weight_mu only": bool(
            torch.allclose(mean_only, x @ layer.weight_mu.T + layer.bias_mu)
        ),
    }
