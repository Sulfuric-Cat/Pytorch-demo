"""Model ensembling: stack_module_state + vmap

From torch-tour core/17, torch.func transforms. Runs on its own; needs torch.

Generated from src/torch_tour/core/t17_func.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import copy
import time
from typing import Any

import torch
from torch import nn
from torch.func import functional_call, grad_and_value, stack_module_state, vmap


def ensemble(members: int = 5, steps: int = 200, seed: int = 0) -> dict[str, Any]:
    """Train and evaluate several networks as one batched computation.

    `stack_module_state` stacks the parameters of equally shaped models along a
    new first dimension. `vmap` over that dimension then runs all members at
    once: here both the training step (`vmap(grad_and_value(loss))`) and the
    final prediction, which is compared with a plain loop over the models.
    """
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    x = torch.linspace(-3, 3, 40).unsqueeze(1)
    y = torch.sin(x) + 0.1 * torch.randn(40, 1, generator=g)
    models = [nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1)) for _ in range(members)]
    params, buffers = stack_module_state(models)
    # The stacked tensors come back as leaves that require grad, for use with
    # an optimizer. torch.func.grad does not need the flag, and without it the
    # update below does not record an autograd graph.
    params = {name: p.detach() for name, p in params.items()}
    # One member's skeleton tells functional_call the architecture. On the
    # "meta" device it holds no data, so its own weights cannot be used by mistake.
    skeleton = copy.deepcopy(models[0]).to("meta")

    def loss(p: dict[str, torch.Tensor], inp: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (functional_call(skeleton, (p, buffers), (inp,)) - target).pow(2).mean()

    def predict(p: dict[str, torch.Tensor], inp: torch.Tensor) -> torch.Tensor:
        return functional_call(skeleton, (p, buffers), (inp,))

    step = vmap(grad_and_value(loss), in_dims=(0, None, None))
    grid = torch.linspace(-5, 5, 101).unsqueeze(1)
    threads = torch.get_num_threads()
    try:
        # The tensors are tiny. With several threads torch splits the batched
        # matrix products across them, and the hand-over costs far more than
        # the arithmetic, especially on a busy machine.
        torch.set_num_threads(1)
        for _ in range(steps):
            # One call returns every member's gradients, stacked like params.
            grads, _losses = step(params, x, y)
            params = {name: p - 0.1 * grads[name] for name, p in params.items()}
        losses = vmap(loss, in_dims=(0, None, None))(params, x, y)
        start = time.perf_counter()
        together = vmap(predict, in_dims=(0, None))(params, grid)
        vmap_ms = (time.perf_counter() - start) * 1e3
    finally:
        torch.set_num_threads(threads)

    # The reference: put each member's weights back and call the models in turn.
    for i, model in enumerate(models):
        model.load_state_dict({name: p[i] for name, p in params.items()})
    start = time.perf_counter()
    with torch.no_grad():
        one_by_one = torch.stack([model(grid) for model in models])
    loop_ms = (time.perf_counter() - start) * 1e3
    return {
        "x": grid.squeeze(1).tolist(),
        "predictions": {f"member {i}": together[i].squeeze(1).tolist() for i in range(members)},
        "mean": together.mean(0).squeeze(1).tolist(),
        "data": (x.squeeze(1).tolist(), y.squeeze(1).tolist()),
        "stacked parameter shapes": {name: tuple(p.shape) for name, p in params.items()},
        "final loss per member": [round(v, 4) for v in losses.tolist()],
        "vmap output equals the loop": bool(torch.allclose(together, one_by_one, atol=1e-5)),
        "max difference": float((together - one_by_one).abs().max()),
        "milliseconds, one noisy call each": {
            "vmap over members": round(vmap_ms, 2),
            "Python loop over models": round(loop_ms, 2),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(ensemble())
