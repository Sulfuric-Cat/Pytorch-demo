"""BatchNorm: train versus eval and the running statistics

From torch-tour core/21, Activations, normalization, dropout and linear layers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t21_activations_norms.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def batchnorm_train_eval(
    momentum: float = 0.1, batches: int = 40, batch_size: int = 32, seed: int = 0
) -> dict[str, Any]:
    """Feed batches from N(3, 2²) and watch what BatchNorm remembers.

    In training mode the layer normalizes with the statistics of the current
    batch and nudges its running estimates toward them. In eval mode it uses
    the running estimates and nothing else. Evaluating before the estimates have
    converged, or training with tiny batches, are the two classic failures.
    """
    g = torch.Generator().manual_seed(seed)
    bn = nn.BatchNorm1d(1, momentum=momentum)
    probe = 3.0 + 2.0 * torch.randn(256, 1, generator=g)

    def eval_std() -> float:
        # What eval mode computes, written out: (x - running_mean) / sqrt(running_var + eps),
        # then the affine weight and bias (1 and 0 here). No batch statistics are involved.
        with torch.no_grad():
            return float(((probe - bn.running_mean) / (bn.running_var + bn.eps).sqrt()).std())

    means, variances, eval_stds = [float(bn.running_mean)], [float(bn.running_var)], [eval_std()]
    for _ in range(batches):
        x = 3.0 + 2.0 * torch.randn(batch_size, 1, generator=g)
        if batch_size == 1:
            break
        bn(x)
        means.append(float(bn.running_mean))
        variances.append(float(bn.running_var))
        eval_stds.append(eval_std())

    with torch.no_grad():
        by_layer = float(bn.eval()(probe).std())
    facts: dict[str, Any] = {
        "eval() output matches the formula (x - mean) / sqrt(var + eps)": abs(
            by_layer - eval_stds[-1]
        )
        < 1e-5,
        # running = (1 - momentum) * running + momentum * batch statistic.
        # Note the direction: this is the opposite of an optimizer's momentum.
        "running_mean (true mean is 3)": means[-1],
        "running_var (true variance is 4)": variances[-1],
        "num_batches_tracked": int(bn.num_batches_tracked),
        "eval-mode output std on fresh data, before any batch": eval_stds[0],
        "eval-mode output std on fresh data, at the end": eval_stds[-1],
    }
    # Batch size 1 with no other dimension: the variance of one value is undefined.
    single = nn.BatchNorm1d(4)
    try:
        single(torch.randn(1, 4, generator=g))
        facts["train mode, input (1, 4)"] = "worked"
    except ValueError as err:
        facts["train mode, input (1, 4)"] = f"ValueError: {err}"
    facts["eval mode, input (1, 4)"] = tuple(single.eval()(torch.randn(1, 4, generator=g)).shape)
    # With a length dimension there is more than one value per channel, so it
    # runs, but the "batch" statistics are now those of a single sample.
    facts["train mode, input (1, 4, 8)"] = tuple(
        nn.BatchNorm1d(4)(torch.randn(1, 4, 8, generator=g)).shape
    )
    # momentum=None switches to a plain cumulative average over all batches.
    cumulative = nn.BatchNorm1d(1, momentum=None)
    for value in (1.0, 2.0, 6.0):
        cumulative(torch.tensor([[value - 1], [value + 1]]))
    facts["momentum=None after batch means 1, 2, 6"] = float(cumulative.running_mean)
    # Without running statistics the layer always uses the batch, even in eval.
    stateless = nn.BatchNorm1d(1, track_running_stats=False).eval()
    with torch.no_grad():
        facts["track_running_stats=False: eval output mean"] = float(stateless(probe).mean().abs())
    facts["track_running_stats=False: buffers"] = len(list(stateless.buffers()))
    return {
        "running_mean": means,
        "running_var": variances,
        "eval output std": eval_stds,
        "facts": facts,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(batchnorm_train_eval())
