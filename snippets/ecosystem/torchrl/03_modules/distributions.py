"""Distributions TorchRL adds to torch.distributions

From torch-tour torchrl/03, Modules: actors, values, distributions, exploration. Runs on its own; needs torch, torchrl.

Generated from src/torch_tour/ecosystem/torchrl/t03_modules.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchrl.modules as rl_modules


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(distributions())
