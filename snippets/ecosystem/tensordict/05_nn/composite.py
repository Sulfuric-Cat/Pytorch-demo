"""CompositeDistribution: one distribution over several named actions

From torch-tour tensordict/05, tensordict.nn modules and distributions. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t05_nn.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import tensordict.nn as tdn
import tensordict.nn.distributions as tdd
import torch


def composite(aggregate: bool = False, batch: int = 4) -> dict[str, Any]:
    """An agent that picks a discrete move and a continuous force needs one joint distribution.

    CompositeDistribution builds one component per entry of a params
    TensorDict and samples a TensorDict. Its log_prob is either one entry
    per component, or their sum when set_composite_lp_aggregate(True) is
    active: the sum is what a policy-gradient loss needs.
    """
    torch.manual_seed(0)
    params = tensordict.TensorDict(
        force={"loc": torch.zeros(batch), "scale": torch.ones(batch)},
        move={"logits": torch.tensor([0.0, 1.0, 2.0]).expand(batch, 3)},
        batch_size=[batch],
    )
    dist = tdd.CompositeDistribution(
        params,
        distribution_map={
            "force": torch.distributions.Normal,
            "move": torch.distributions.Categorical,
        },
    )
    sample = dist.sample()
    # The setting is read when log_prob runs, so only the call inside the block
    # is affected; the context manager restores the previous value on exit.
    with tdn.set_composite_lp_aggregate(aggregate):
        active = tdn.composite_lp_aggregate()
        lp = dist.log_prob(sample)
    by_hand = torch.distributions.Normal(0.0, 1.0).log_prob(
        sample["force"]
    ) + torch.distributions.Categorical(logits=params["move", "logits"]).log_prob(sample["move"])
    total = lp if isinstance(lp, torch.Tensor) else sum(lp.values())
    return {
        "components": list(dist),
        "sample": repr(sample),
        "composite_lp_aggregate() inside / outside": (active, tdn.composite_lp_aggregate()),
        "log_prob type": type(lp).__name__,
        "log_prob": repr(lp) if not isinstance(lp, torch.Tensor) else lp.tolist(),
        "sum equals the sum of the parts": bool(torch.allclose(total, by_hand)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(composite())
