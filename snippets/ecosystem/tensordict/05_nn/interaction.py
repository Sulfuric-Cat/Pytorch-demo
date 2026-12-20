"""Probabilistic modules and interaction types

From torch-tour tensordict/05, tensordict.nn modules and distributions. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t05_nn.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import tensordict.nn as tdn
import torch
from torch import nn


def _policy(seed: int = 0) -> Any:
    """obs -> MLP -> (loc, scale) -> Normal -> action, with the log-probability written too."""
    torch.manual_seed(seed)
    Mod = tdn.TensorDictModule
    return tdn.ProbabilisticTensorDictSequential(
        Mod(nn.Sequential(nn.Linear(3, 16), nn.Tanh(), nn.Linear(16, 2)), ["obs"], ["params"]),
        # NormalParamExtractor splits the last dim in two halves: the first is
        # the mean, the second goes through a positive mapping to be a scale.
        Mod(tdn.NormalParamExtractor(), in_keys=["params"], out_keys=["loc", "scale"]),
        tdn.ProbabilisticTensorDictModule(
            in_keys=["loc", "scale"],
            out_keys=["action"],
            distribution_class=torch.distributions.Normal,
            return_log_prob=True,
        ),
    )


def interaction(kind: str = "random", samples: int = 500, seed: int = 0) -> dict[str, Any]:
    """The same policy can sample (training, exploration) or act greedily (evaluation).

    set_interaction_type chooses, for a block of code, how every
    probabilistic module reads its distribution: RANDOM samples, MODE /
    MEAN / MEDIAN / DETERMINISTIC read that attribute. Outside the block each
    module uses its own default_interaction_type.
    """
    policy = _policy(seed)
    # One observation repeated: any spread in the actions comes from sampling.
    td = tensordict.TensorDict(obs=torch.zeros(samples, 3), batch_size=[samples])
    with torch.no_grad(), tdn.set_interaction_type(kind):
        active = tdn.interaction_type()
        try:
            out = policy(td)
        except NotImplementedError as err:
            # MEDIAN reads dist.median, which torch.distributions.Normal does
            # not define: the interaction type must suit the distribution.
            return {"interaction_type() inside": str(active), "error": f"{err}"}
        dist = policy.get_dist(td)
    return {
        "interaction_type() inside": str(active),
        "interaction_type() outside": str(tdn.interaction_type()),
        "InteractionType members": [t.name for t in tdn.InteractionType],
        "keys written": list(out.keys()),
        "distribution": f"{type(dist).__name__}, batch_shape={list(dist.batch_shape)}",
        "loc, scale": (out["loc"][0].tolist(), out["scale"][0].tolist()),
        "action std over the batch": out["action"].std(0).tolist(),
        "action[:, 0]": out["action"][:, 0],
        "log_prob matches the written entry": bool(
            torch.allclose(policy.log_prob(out), out["action_log_prob"])
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(interaction())
