"""Target networks: SoftUpdate and HardUpdate

From torch-tour torchrl/06, Objectives and value estimators. Runs on its own; needs torch, torchrl.

Generated from src/torch_tour/ecosystem/torchrl/t06_objectives.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torchrl.data as rl_data
import torchrl.modules as rl_modules
import torchrl.objectives as O

_OBS, _ACT, _N = 4, 2, 4  # observation size, continuous action size, discrete actions


def _discrete_spec() -> Any:
    return rl_data.OneHot(_N)


def _qvalue_actor() -> Any:
    return rl_modules.QValueActor(
        rl_modules.MLP(in_features=_OBS, out_features=_N, num_cells=[32]),
        in_keys=["observation"],
        spec=_discrete_spec(),
    )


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(target_updates())
