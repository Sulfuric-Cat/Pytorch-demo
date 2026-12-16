"""torchrl/06 · Objectives and value estimators.

In TorchRL an algorithm is mostly its loss: a LossModule takes the actor and
critic networks, keeps the copies it needs (target networks), reads a batch
TensorDict and returns a TensorDict of named loss terms plus diagnostics.
This topic builds every loss that runs on a small vector task, steps each one
once on fake data, lists what it returns, then compares the value estimators
(TD(0), TD(1), TD(lambda), GAE, V-trace) on one trajectory and shows how soft
and hard target updates move a target network.

Docs: https://docs.pytorch.org/rl/stable/reference/objectives.html
      https://docs.pytorch.org/rl/stable/reference/objectives_value.html
      https://docs.pytorch.org/rl/stable/tutorials/coding_ppo.html
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import torch
from torch import nn

from torch_tour.ecosystem.torchrl.t01_envs_specs import make_point_mass
from torch_tour.ecosystem.torchrl.t07_ppo import one_thread
from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

tensordict = optional_import("tensordict")
td_nn = optional_import("tensordict.nn")
rl_data = optional_import("torchrl.data")
rl_modules = optional_import("torchrl.modules")
td_modules = optional_import("torchrl.modules.tensordict_module")
O = optional_import("torchrl.objectives")  # noqa: E741 (the module's usual alias)
value_mod = optional_import("torchrl.objectives.value")

_LOSSES = (
    "DQNLoss",
    "DiscreteCQLLoss",
    "PPOLoss",
    "ClipPPOLoss",
    "KLPENPPOLoss",
    "A2CLoss",
    "ReinforceLoss",
    "SACLoss",
    "DiscreteSACLoss",
    "DDPGLoss",
    "TD3Loss",
    "TD3BCLoss",
    "REDQLoss",
    "IQLLoss",
    "DiscreteIQLLoss",
    "CQLLoss",
    "CrossQLoss",
    "TQCLoss",
    "BCLoss",
)

TOPIC = Topic(
    id="torchrl/06",
    title="Objectives and value estimators",
    summary=(
        "Nineteen losses (DQN, PPO, A2C, REINFORCE, SAC, DDPG, TD3, REDQ, IQL, CQL, CrossQ, "
        "TQC, BC and their discrete or penalized variants) built and stepped once on fake "
        "data with the keys each returns; the value estimators TD(0), TD(1), TD(lambda), GAE "
        "and V-trace on one trajectory; SoftUpdate and HardUpdate moving a target network."
    ),
    requires=("lib:torchrl",),
    apis=(
        Api("torchrl.objectives.LossModule"),
        Api("torchrl.objectives.LossModule.make_value_estimator"),
        *(Api(f"torchrl.objectives.{name}") for name in _LOSSES),
        Api("torchrl.objectives.ValueEstimators"),
        Api("torchrl.objectives.SoftUpdate"),
        Api("torchrl.objectives.HardUpdate"),
        Api("torchrl.objectives.value.GAE"),
        Api("torchrl.objectives.value.TD0Estimator"),
        Api("torchrl.objectives.value.TD1Estimator"),
        Api("torchrl.objectives.value.TDLambdaEstimator"),
        Api("torchrl.objectives.value.VTrace"),
        Api("torchrl.objectives.value.ValueEstimatorBase"),
    ),
    docs=(
        "https://docs.pytorch.org/rl/stable/reference/objectives.html",
        "https://docs.pytorch.org/rl/stable/tutorials/coding_ppo.html",
        "https://docs.pytorch.org/rl/stable/tutorials/coding_dqn.html",
        "https://docs.pytorch.org/rl/stable/tutorials/coding_ddpg.html",
    ),
)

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


def _deterministic_actor() -> Any:
    return td_modules.Actor(
        nn.Sequential(
            rl_modules.MLP(in_features=_OBS, out_features=_ACT, num_cells=[32]), nn.Tanh()
        ),
        in_keys=["observation"],
        spec=_continuous_spec(),
    )


def _critic() -> Any:
    return rl_modules.ValueOperator(
        rl_modules.MLP(in_features=_OBS, out_features=1, num_cells=[32]), in_keys=["observation"]
    )


class _QNet(nn.Module):
    """Q(s, a): the observation and the action concatenated into one MLP."""

    def __init__(self, outputs: int = 1) -> None:
        super().__init__()
        self.mlp = rl_modules.MLP(in_features=_OBS + _ACT, out_features=outputs, num_cells=[32])

    def forward(self, observation: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([observation, action], -1))


def _qvalue(outputs: int = 1) -> Any:
    # "state_action_value" is the key the actor-critic losses read.
    return rl_modules.ValueOperator(
        _QNet(outputs), in_keys=["observation", "action"], out_keys=["state_action_value"]
    )


def _discrete_spec() -> Any:
    return rl_data.OneHot(_N)


def _qvalue_actor() -> Any:
    return rl_modules.QValueActor(
        rl_modules.MLP(in_features=_OBS, out_features=_N, num_cells=[32]),
        in_keys=["observation"],
        spec=_discrete_spec(),
    )


def _discrete_actor() -> Any:
    return td_modules.ProbabilisticActor(
        td_nn.TensorDictModule(
            rl_modules.MLP(in_features=_OBS, out_features=_N, num_cells=[32]),
            in_keys=["observation"],
            out_keys=["logits"],
        ),
        in_keys=["logits"],
        spec=_discrete_spec(),
        distribution_class=rl_modules.OneHotCategorical,
        return_log_prob=True,
    )


def _action_values(key: str = "action_value") -> Any:
    """One value per discrete action. DiscreteSACLoss reads "action_value",
    DiscreteIQLLoss "state_action_value": the default keys differ per loss."""
    return rl_modules.ValueOperator(
        rl_modules.MLP(in_features=_OBS, out_features=_N, num_cells=[32]),
        in_keys=["observation"],
        out_keys=[key],
    )


def fake_batch(size: int = 32, discrete: bool = False, actor: Any = None, seed: int = 0) -> Any:
    """A batch of transitions shaped like collector output, with random contents.

    On-policy losses compare the current policy with the one that collected
    the data, so when an actor is given it fills in the action and its
    log-probability (and the distribution parameters) the way a collector
    would.
    """
    g = torch.Generator().manual_seed(seed)
    if discrete:
        action = torch.nn.functional.one_hot(torch.randint(_N, (size,), generator=g), _N)
    else:
        action = torch.rand(size, _ACT, generator=g) * 2 - 1
    data = tensordict.TensorDict(
        {
            "observation": torch.randn(size, _OBS, generator=g),
            "action": action,
            ("next", "observation"): torch.randn(size, _OBS, generator=g),
            ("next", "reward"): torch.randn(size, 1, generator=g),
            ("next", "done"): torch.zeros(size, 1, dtype=torch.bool),
            ("next", "terminated"): torch.zeros(size, 1, dtype=torch.bool),
        },
        batch_size=[size],
    )
    if actor is not None:
        with torch.no_grad(), rl_modules_exploration():
            actor(data)
    return data


def rl_modules_exploration() -> Any:
    """Sample actions as a collector would (RANDOM exploration)."""
    from torchrl.envs import ExplorationType, set_exploration_type

    return set_exploration_type(ExplorationType.RANDOM)


def _builders() -> dict[str, tuple[str, Callable[[], tuple[Any, Any]]]]:
    """name -> (family, function returning (loss module, batch))."""

    def on_policy(cls: Any, **kwargs: Any) -> Callable[[], tuple[Any, Any]]:
        def build() -> tuple[Any, Any]:
            actor = _gaussian_actor()
            loss = cls(actor, _critic(), **kwargs)
            # GAE fills "advantage" and "value_target" inside the loss when
            # the batch does not have them yet.
            loss.make_value_estimator(O.ValueEstimators.GAE, gamma=0.99, lmbda=0.95)
            return loss, fake_batch(actor=actor)

        return build

    cont, disc = _continuous_spec, _discrete_spec
    return {
        "DQNLoss": (
            "value-based",
            lambda: (O.DQNLoss(_qvalue_actor(), action_space=disc()), fake_batch(discrete=True)),
        ),
        "DiscreteCQLLoss": (
            "offline",
            lambda: (
                O.DiscreteCQLLoss(_qvalue_actor(), action_space=disc()),
                fake_batch(discrete=True),
            ),
        ),
        "PPOLoss": ("on-policy", on_policy(O.PPOLoss)),
        "ClipPPOLoss": ("on-policy", on_policy(O.ClipPPOLoss)),
        "KLPENPPOLoss": ("on-policy", on_policy(O.KLPENPPOLoss)),
        "A2CLoss": ("on-policy", on_policy(O.A2CLoss)),
        "ReinforceLoss": ("on-policy", on_policy(O.ReinforceLoss)),
        "SACLoss": (
            "off-policy actor-critic",
            lambda: (O.SACLoss(_gaussian_actor(), _qvalue(), action_spec=cont()), fake_batch()),
        ),
        "DiscreteSACLoss": (
            "off-policy actor-critic",
            lambda: (
                O.DiscreteSACLoss(
                    _discrete_actor(), _action_values(), action_space=disc(), num_actions=_N
                ),
                fake_batch(discrete=True),
            ),
        ),
        "DDPGLoss": (
            "off-policy actor-critic",
            lambda: (O.DDPGLoss(_deterministic_actor(), _qvalue()), fake_batch()),
        ),
        "TD3Loss": (
            "off-policy actor-critic",
            lambda: (
                O.TD3Loss(_deterministic_actor(), _qvalue(), action_spec=cont()),
                fake_batch(),
            ),
        ),
        "TD3BCLoss": (
            "offline",
            lambda: (
                O.TD3BCLoss(_deterministic_actor(), _qvalue(), action_spec=cont()),
                fake_batch(),
            ),
        ),
        "REDQLoss": (
            "off-policy actor-critic",
            lambda: (O.REDQLoss(_gaussian_actor(), _qvalue(), action_spec=cont()), fake_batch()),
        ),
        "IQLLoss": (
            "offline",
            lambda: (O.IQLLoss(_gaussian_actor(), _qvalue(), _critic()), fake_batch()),
        ),
        "DiscreteIQLLoss": (
            "offline",
            lambda: (
                O.DiscreteIQLLoss(
                    _discrete_actor(),
                    _action_values("state_action_value"),
                    _critic(),
                    action_space=disc(),
                ),
                fake_batch(discrete=True),
            ),
        ),
        "CQLLoss": (
            "offline",
            lambda: (O.CQLLoss(_gaussian_actor(), _qvalue(), action_spec=cont()), fake_batch()),
        ),
        "CrossQLoss": (
            "off-policy actor-critic",
            lambda: (O.CrossQLoss(_gaussian_actor(), _qvalue(), action_spec=cont()), fake_batch()),
        ),
        # TQC's critics predict 25 quantiles of the return instead of its mean.
        "TQCLoss": (
            "off-policy actor-critic",
            lambda: (O.TQCLoss(_gaussian_actor(), _qvalue(25), action_spec=cont()), fake_batch()),
        ),
        "BCLoss": (
            "imitation",
            lambda: (O.BCLoss(_deterministic_actor(), loss_function="l2"), fake_batch()),
        ),
    }


@demo("Every loss, built and stepped once")
def loss_gallery(seed: int = 0) -> list[dict[str, Any]]:
    """Build each loss, run one forward and backward pass, and list what it returns.

    Entries starting with "loss" are the terms to sum and backpropagate; the
    rest are diagnostics worth logging (entropy, clip fraction, alpha, TD
    errors). Losses with target networks get a SoftUpdate, the usual pairing.
    """
    torch.manual_seed(seed)
    rows = []
    # One thread: for networks this small, the thread pool's hand-offs cost
    # more than the arithmetic (measured 0.1 s here against 4 s on a busy
    # 4-core machine).
    with one_thread():
        for name, (family, build) in _builders().items():
            rows.append(_step_loss(name, family, build))
    return rows


def _step_loss(name: str, family: str, build: Callable[[], tuple[Any, Any]]) -> dict[str, Any]:
    """Build one loss, run forward and backward once, and describe the result."""
    with warnings.catch_warnings():
        # BCLoss warns about an internal attribute name; harmless here.
        warnings.simplefilter("ignore", UserWarning)
        loss, data = build()
    target = "-"
    try:
        # Losses that keep target copies need an updater; the others raise.
        O.SoftUpdate(loss, eps=0.995)
        target = "SoftUpdate"
    except RuntimeError:
        pass
    out = loss(data)
    terms = {k: v for k, v in out.items() if k.startswith("loss")}
    total = sum(terms.values())
    total.backward()
    graded = sum(p.grad is not None for p in loss.parameters())
    return {
        "loss": name,
        "family": family,
        "loss terms": ", ".join(sorted(terms)),
        "other outputs": ", ".join(sorted(set(out.keys()) - set(terms))) or "-",
        "sum of loss terms": float(total.detach()),
        "parameters with a gradient": f"{graded} / {sum(1 for _ in loss.parameters())}",
        "target network": target,
        "is a LossModule": isinstance(loss, O.LossModule),
    }


def _trajectory(steps: int, max_steps: int, seed: int) -> tuple[Any, Any, Any]:
    """One rollout of the point mass, with a value network and an actor."""
    torch.manual_seed(seed)
    actor = _gaussian_actor()
    value = _critic()
    env = make_point_mass(max_steps=max_steps, seed=seed)
    with torch.no_grad(), rl_modules_exploration():
        data = env.rollout(steps, actor, break_when_any_done=False)
    return data, value, actor


@demo("Value estimators on one trajectory")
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


@demo("Choosing a loss's value estimator")
def loss_value_estimator(seed: int = 0) -> dict[str, Any]:
    """`make_value_estimator` swaps the advantage computation inside a loss.

    The loss computes advantages itself when the batch has none; in a PPO
    loop they are usually computed once per batch before the epochs, which
    is the same estimator called directly (torchrl/07).
    """
    torch.manual_seed(seed)
    actor = _gaussian_actor()
    loss = O.ClipPPOLoss(actor, _critic())
    data = fake_batch(actor=actor)
    out = {
        "default estimator": type(loss.value_estimator).__name__
        if loss.value_estimator is not None
        else None
    }
    # The same batch each time: only the advantage computation changes, so
    # the differences in loss_objective come from the estimator alone.
    for kind in (O.ValueEstimators.TD0, O.ValueEstimators.TDLambda, O.ValueEstimators.GAE):
        loss.make_value_estimator(
            kind, gamma=0.99, **({"lmbda": 0.95} if kind != O.ValueEstimators.TD0 else {})
        )
        with torch.no_grad():
            result = loss(data.clone())
        out[f"{kind.name}: estimator class"] = type(loss.value_estimator).__name__
        out[f"{kind.name}: loss_objective"] = float(result["loss_objective"])
    return out


@demo("Target networks: SoftUpdate and HardUpdate")
def target_updates(eps: float = 0.9, interval: int = 3, steps: int = 10) -> dict[str, Any]:
    """How far the target network trails the online network.

    The online weights are shifted by +1 once (as a big optimizer step
    would). SoftUpdate then closes the gap by a factor eps per step
    (Polyak averaging: target = eps * target + (1 - eps) * online);
    HardUpdate copies the online weights every `interval` steps.
    """

    def gap_curve(make_updater: Callable[[Any], Any]) -> list[float]:
        torch.manual_seed(0)
        loss = O.DQNLoss(_qvalue_actor(), action_space=_discrete_spec(), delay_value=True)
        # Creating the updater first copies the online weights to the target.
        updater = make_updater(loss)
        with torch.no_grad():
            for p in loss.value_network_params.values(True, True):
                p.add_(1.0)
        gaps = []
        for _ in range(steps + 1):
            online = loss.value_network_params.flatten_keys().detach()
            target = loss.target_value_network_params.flatten_keys().detach()
            gaps.append(
                float(
                    sum((online[k] - target[k]).abs().mean() for k in online.keys(True, True))
                    / len(online.keys())
                )
            )
            updater.step()
        return gaps

    return {
        f"SoftUpdate(eps={eps})": gap_curve(lambda loss: O.SoftUpdate(loss, eps=eps)),
        f"HardUpdate(interval={interval})": gap_curve(
            lambda loss: O.HardUpdate(loss, value_network_update_interval=interval)
        ),
    }
