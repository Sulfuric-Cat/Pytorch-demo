"""probs or logits, and other helpers

From torch-tour core/08, Probability distributions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t08_distributions.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributions as D
from torch.distributions.utils import (
    broadcast_all,
    clamp_probs,
    logits_to_probs,
    probs_to_logits,
    tril_matrix_to_vec,
    vec_to_tril_matrix,
)


def probs_and_logits() -> dict[str, Any]:
    """The two ways to parameterize discrete distributions, and `distributions.utils`.

    Networks output unbounded scores (logits). Passing them as `logits=` lets
    the distribution work in log space, which avoids the overflow and log(0)
    that an explicit softmax followed by `probs=` invites.
    """
    scores = torch.tensor([1.0, 2.0, 3.0])
    by_logits = D.Categorical(logits=scores)
    by_probs = D.Categorical(probs=scores)  # unnormalized probs are normalized

    binary = torch.tensor([0.2, 0.8])
    lower = vec_to_tril_matrix(torch.arange(1.0, 7.0))
    return {
        "Categorical(logits=[1, 2, 3]).probs  (softmax)": by_logits.probs,
        "Categorical(probs=[1, 2, 3]).probs  (divided by the sum)": by_probs.probs,
        # logits are stored normalized, so that they are log-probabilities.
        "Categorical(logits=[1, 2, 3]).logits": by_logits.logits,
        "Bernoulli(logits=0).probs": D.Bernoulli(logits=0.0).probs,
        # Extreme logits stay finite in log space where probs would round to 0.
        "Bernoulli(logits=-200).log_prob(1)": D.Bernoulli(logits=-200.0).log_prob(
            torch.tensor(1.0)
        ),
        "probs_to_logits([.2, .8])  (log)": probs_to_logits(binary),
        "probs_to_logits([.2, .8], is_binary=True)  (log-odds)": probs_to_logits(
            binary, is_binary=True
        ),
        "logits_to_probs([0, 1])  (softmax)": logits_to_probs(torch.tensor([0.0, 1.0])),
        "logits_to_probs([0, 1], is_binary=True)  (sigmoid)": logits_to_probs(
            torch.tensor([0.0, 1.0]), is_binary=True
        ),
        # Keeps probabilities a hair away from 0 and 1 so their logs are finite.
        "clamp_probs([0, 1])": clamp_probs(torch.tensor([0.0, 1.0])),
        # How every distribution makes its parameters the same shape.
        "broadcast_all(1.0, zeros(3), zeros(2, 1)) shapes": [
            tuple(t.shape) for t in broadcast_all(1.0, torch.zeros(3), torch.zeros(2, 1))
        ],
        "vec_to_tril_matrix([1..6])": lower,
        "tril_matrix_to_vec(that)": tril_matrix_to_vec(lower),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(probs_and_logits())
