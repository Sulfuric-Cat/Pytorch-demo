"""Per-sample gradients: vmap(grad(f))

From torch-tour core/17, torch.func transforms. Runs on its own; needs torch.

Generated from src/torch_tour/core/t17_func.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import time
from typing import Any

import torch
from torch import nn
from torch.func import functional_call, grad, jacrev, vmap


def per_sample_gradients(batch: int = 8, seed: int = 0) -> dict[str, Any]:
    """The gradient of each sample's loss, three ways.

    `.backward()` on a batch gives the sum over samples. Differential privacy,
    influence estimates and gradient-noise studies need each sample's gradient.
    The loop is the obvious way, the Jacobian of the loss vector the naive
    vectorized way, and `vmap(grad(loss_of_one_sample))` the efficient one.
    """
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1))
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, 4, generator=g)
    y = torch.randn(batch, 1, generator=g)
    params = {name: p.detach() for name, p in model.named_parameters()}

    def sample_loss(p: dict[str, torch.Tensor], xi: torch.Tensor, yi: torch.Tensor) -> torch.Tensor:
        # Written for ONE sample; the module still wants a batch dimension.
        prediction = functional_call(model, p, (xi.unsqueeze(0),))
        return (prediction - yi.unsqueeze(0)).pow(2).mean()

    def norms(grads: dict[str, torch.Tensor]) -> torch.Tensor:
        flat = torch.cat([grads[name].reshape(batch, -1) for name in params], dim=1)
        return flat.norm(dim=1)

    start = time.perf_counter()
    # Parameters are shared (None), samples are mapped over (0).
    vectorized = vmap(grad(sample_loss), in_dims=(None, 0, 0))(params, x, y)
    vmap_ms = (time.perf_counter() - start) * 1e3

    start = time.perf_counter()
    looped: dict[str, list[torch.Tensor]] = {name: [] for name in params}
    for i in range(batch):
        model.zero_grad()
        (model(x[i : i + 1]) - y[i : i + 1]).pow(2).mean().backward()
        for name, p in model.named_parameters():
            looped[name].append(p.grad.clone())
    by_loop = {name: torch.stack(parts) for name, parts in looped.items()}
    loop_ms = (time.perf_counter() - start) * 1e3

    def all_losses(p: dict[str, torch.Tensor]) -> torch.Tensor:
        return (functional_call(model, p, (x,)) - y).pow(2).mean(dim=1)

    start = time.perf_counter()
    # Naive: treat the losses as a vector function and take its full Jacobian.
    # Every one of the `batch` backward passes runs over the whole batch,
    # although sample i only ever influences loss i.
    naive = jacrev(all_losses)(params)
    naive_ms = (time.perf_counter() - start) * 1e3

    model.zero_grad()
    (model(x) - y).pow(2).mean().backward()
    first = next(iter(params))
    return {
        "norms": {
            "vmap(grad)": norms(vectorized).tolist(),
            "Python loop": norms(by_loop).tolist(),
            "jacrev of the loss vector": norms(naive).tolist(),
        },
        "shapes from vmap(grad)": {name: tuple(t.shape) for name, t in vectorized.items()},
        "vmap equals the loop": all(
            torch.allclose(vectorized[name], by_loop[name], atol=1e-6) for name in params
        ),
        "the naive Jacobian equals the loop": all(
            torch.allclose(naive[name], by_loop[name], atol=1e-6) for name in params
        ),
        # The ordinary batch gradient is the average of the per-sample ones.
        "mean of per-sample gradients equals the batch gradient": bool(
            torch.allclose(
                vectorized[first].mean(0), dict(model.named_parameters())[first].grad, atol=1e-6
            )
        ),
        "milliseconds, one noisy call each": {
            "vmap(grad)": round(vmap_ms, 2),
            "Python loop": round(loop_ms, 2),
            "jacrev of the loss vector": round(naive_ms, 2),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(per_sample_gradients())
