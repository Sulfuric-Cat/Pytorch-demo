"""Choosing a loss's value estimator

From torch-tour torchrl/06, Objectives and value estimators. Runs on its own; needs tensordict, torch, torchrl.

Generated from src/torch_tour/ecosystem/torchrl/t06_objectives.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import tensordict.nn as td_nn
import torch
import torchrl.data as rl_data
import torchrl.modules as rl_modules
import torchrl.modules.tensordict_module as td_modules
import torchrl.objectives as O
from torch import nn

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


if __name__ == "__main__":
    from pprint import pprint

    pprint(loss_value_estimator())
