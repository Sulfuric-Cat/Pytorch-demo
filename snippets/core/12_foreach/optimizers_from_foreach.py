"""SGD with momentum and Adam written with torch.foreach

From torch-tour core/12, Foreach operations. Runs on its own; needs torch.

Generated from src/torch_tour/core/t12_foreach.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

FE = torch.foreach


def _model(seed: int) -> nn.Module:
    # nn.Linear draws its initial weights from the global generator. fork_rng
    # restores that generator afterwards, so seeding here changes nothing outside.
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return nn.Sequential(
            nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 1)
        )


def _gradients(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    model.zero_grad(set_to_none=True)
    loss = nn.functional.mse_loss(model(x), y)
    loss.backward()
    return loss.item()


def optimizers_from_foreach(
    steps: int = 30, lr: float = 0.01, momentum: float = 0.9, seed: int = 0
) -> dict[str, Any]:
    """Re-implement two optimizer steps with list operations and compare with torch.optim.

    This is how torch.optim's own `foreach=True` code path is built (it calls
    the private `torch._foreach_*` spellings of the same operators). Each
    update below is a handful of calls for the whole parameter list. By
    default (`foreach=None`) torch.optim takes that path only when every
    parameter is on CUDA, XPU, MTIA or a PrivateUse1 device; on CPU it loops.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(64, 4, generator=g)
    y = (x[:, :1] * x[:, 1:2]).sin()

    # --- SGD with momentum (dampening 0, no Nesterov, no weight decay) ---
    reference, mine = _model(seed), _model(seed)
    sgd = torch.optim.SGD(reference.parameters(), lr=lr, momentum=momentum)
    params = list(mine.parameters())
    buffers: list[torch.Tensor] | None = None
    sgd_loss = []
    for _ in range(steps):
        sgd_loss.append(_gradients(reference, x, y))
        sgd.step()
        _gradients(mine, x, y)
        grads = [p.grad for p in params]
        with torch.no_grad():
            if buffers is None:
                # The first step starts the momentum buffer at the gradient itself.
                buffers = list(FE.clone(grads))
            else:
                # buf = momentum * buf + grad
                FE.mul_(buffers, momentum)
                FE.add_(buffers, grads)
            # p = p - lr * buf
            FE.add_(params, buffers, alpha=-lr)
    sgd_error = max(
        float((a - b).detach().abs().max())
        for a, b in zip(reference.parameters(), params, strict=True)
    )

    # --- Adam (no weight decay, no amsgrad) ---
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    reference, mine = _model(seed), _model(seed)
    adam = torch.optim.Adam(reference.parameters(), lr=lr, betas=(beta1, beta2), eps=eps)
    params = list(mine.parameters())
    exp_avg = [torch.zeros_like(p) for p in params]
    exp_avg_sq = [torch.zeros_like(p) for p in params]
    adam_loss = []
    for step in range(1, steps + 1):
        adam_loss.append(_gradients(reference, x, y))
        adam.step()
        _gradients(mine, x, y)
        grads = [p.grad for p in params]
        with torch.no_grad():
            # m = beta1 * m + (1 - beta1) * g, written as a lerp toward g.
            FE.lerp_(exp_avg, grads, 1 - beta1)
            # v = beta2 * v + (1 - beta2) * g * g
            FE.mul_(exp_avg_sq, beta2)
            FE.addcmul_(exp_avg_sq, grads, grads, value=1 - beta2)
            # Bias correction undoes the pull toward the zero start values.
            step_size = lr / (1 - beta1**step)
            denom = FE.sqrt(exp_avg_sq)
            FE.div_(denom, (1 - beta2**step) ** 0.5)
            FE.add_(denom, eps)
            # p = p - step_size * m / denom
            FE.addcdiv_(params, exp_avg, denom, value=-step_size)
    adam_error = max(
        float((a - b).detach().abs().max())
        for a, b in zip(reference.parameters(), params, strict=True)
    )
    return {
        "loss": {"SGD with momentum": sgd_loss, "Adam": adam_loss},
        "parameter tensors": len(params),
        "SGD: largest |difference| to torch.optim.SGD": sgd_error,
        "Adam: largest |difference| to torch.optim.Adam": adam_error,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(optimizers_from_foreach())
