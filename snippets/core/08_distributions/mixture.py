"""MixtureSameFamily: a weighted sum of components

From torch-tour core/08, Probability distributions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t08_distributions.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributions as D


def mixture(weight: float = 0.3, separation: float = 3.0, n: int = 2000) -> dict[str, Any]:
    """A two-component Gaussian mixture: its density, its parts and its samples.

    The mixture marginalizes the hidden component choice inside `log_prob`
    (a logsumexp over components), which is exactly the likelihood that EM or
    gradient descent maximizes when fitting clusters.
    """
    torch.manual_seed(0)
    weights = torch.tensor([weight, 1 - weight])
    locs = torch.tensor([-separation / 2, separation / 2])
    scales = torch.tensor([0.5, 1.0])
    # The rightmost batch dimension of the component distribution indexes the
    # components; the Categorical says how often each is picked.
    components = D.Normal(locs, scales)
    gmm = D.MixtureSameFamily(D.Categorical(probs=weights), components)

    x = torch.linspace(float(locs[0]) - 3, float(locs[1]) + 4, 300)
    parts = components.log_prob(x[:, None]).exp() * weights
    by_hand = torch.logsumexp(weights.log() + components.log_prob(x[:, None]), dim=1)

    # Components can be multivariate: wrap them in Independent first.
    blobs = D.MixtureSameFamily(
        D.Categorical(probs=weights),
        D.Independent(D.Normal(torch.stack([locs, locs.flip(0)], dim=1), 0.5), 1),
    )
    return {
        "x": x,
        "curves": {
            "mixture density": gmm.log_prob(x).exp(),
            f"{weight:.2f} x component 0": parts[:, 0],
            f"{1 - weight:.2f} x component 1": parts[:, 1],
        },
        "samples": gmm.sample((n,)),
        "facts": {
            "batch_shape, event_shape": (tuple(gmm.batch_shape), tuple(gmm.event_shape)),
            "mean (weights @ component means)": round(float(gmm.mean), 4),
            "variance": round(float(gmm.variance), 4),
            "log_prob equals logsumexp over components": bool(
                torch.allclose(gmm.log_prob(x), by_hand, atol=1e-5)
            ),
            "has_rsample": gmm.has_rsample,
            "2-D mixture: batch_shape, event_shape": (
                tuple(blobs.batch_shape),
                tuple(blobs.event_shape),
            ),
            "2-D mixture: sample((4,)).shape": tuple(blobs.sample((4,)).shape),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(mixture())
