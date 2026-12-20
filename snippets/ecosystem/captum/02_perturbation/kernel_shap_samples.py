"""KernelShap's coalition sampler

From torch-tour captum/02, Perturbation-based attribution. Runs on its own; needs captum, torch.

Generated from src/torch_tour/ecosystem/captum/t02_perturbation.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import captum.attr as attr
import torch
from torch import nn


def kernel_shap_samples(n_features: int = 6, n_draws: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Draw coalitions from KernelShap's sampler and count their sizes.

    The Shapley kernel gives most weight to coalitions that are almost empty
    or almost full, because those isolate single features best. Instead of
    weighting uniform samples, Captum draws the size k with probability
    proportional to (M - 1) / (k (M - k)) and then k features uniformly. The
    first two draws are always the full and the empty coalition, which pin
    the fitted linear model to f(x) and f(baseline).
    """
    model = nn.Linear(n_features, 1)
    k = torch.arange(n_features, dtype=torch.float)
    # The same size distribution KernelShap.attribute builds internally; the
    # generator needs it passed in when called on its own. Size 0 gets
    # probability 0 (the division by zero is overwritten).
    probs = (n_features - 1) / (k * (n_features - k))
    probs[0] = 0.0
    torch.manual_seed(seed)
    generator = attr.KernelShap(model).kernel_shap_perturb_generator(
        torch.zeros(1, n_features),
        num_interp_features=n_features,
        num_select_distribution=torch.distributions.Categorical(probs),
    )
    draws = [next(generator) for _ in range(n_draws)]
    sizes = torch.tensor([int(d.sum()) for d in draws])
    counts = torch.bincount(sizes, minlength=n_features + 1)
    return {
        "coalition size": list(range(n_features + 1)),
        "count": counts.tolist(),
        "first two draws": [draws[0].tolist(), draws[1].tolist()],
        "size probabilities (k = 1 .. M-1)": (probs[1:] / probs.sum()).tolist(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(kernel_shap_samples())
