"""Muon and Adafactor: read the constraints first

From torch-tour core/26, Optimizers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t26_optimizers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import torch
from torch import nn


@contextlib.contextmanager
def _one_thread() -> Iterator[None]:
    """Run the enclosed tiny-model code on a single thread.

    For tensors this small the arithmetic costs less than handing work to the
    thread pool, and when other processes compete for the cores those hand-offs
    can stall: the same loop was measured at 0.1 s on one thread and over 10 s
    on four on a busy machine. The thread count is process-wide state, so it is
    always put back.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def muon_and_adafactor(rows: int = 64, cols: int = 32, ns_steps: int = 5) -> dict[str, Any]:
    """What is special about the two newest algorithms, checked on the installed version.

    Muon orthogonalises the update of a weight matrix, so it accepts 2-D
    parameters only. Adafactor stores one row and one column statistic per
    matrix instead of one number per weight, which is why its state is tiny.
    """
    g = torch.Generator().manual_seed(0)
    out: dict[str, Any] = {}

    # --- Muon: shape constraint ---
    for shape in ((8,), (4, 8), (4, 2, 3, 3)):
        try:
            torch.optim.Muon([nn.Parameter(torch.zeros(shape))])
            out[f"Muon accepts shape {shape}"] = True
        except ValueError as err:
            out[f"Muon accepts shape {shape}"] = f"no: {err}"

    # --- Muon: the update has (nearly) equal singular values ---
    weight = nn.Parameter(torch.randn(4, 6, generator=g))
    before = weight.detach().clone()
    # A gradient whose rows differ in size by a factor of 100.
    gradient = torch.randn(4, 6, generator=g) * torch.tensor([[10.0], [3.0], [1.0], [0.1]])
    # momentum=0 and weight_decay=0 so that the step is the orthogonalised gradient alone.
    muon = torch.optim.Muon(
        [weight], lr=1.0, momentum=0.0, nesterov=False, weight_decay=0.0, ns_steps=ns_steps
    )
    weight.grad = gradient.clone()
    muon.step()
    update = before - weight.detach()
    out["singular values of the gradient"] = torch.linalg.svdvals(gradient)
    # Newton-Schulz with few steps pushes singular values towards 1 without
    # landing exactly on it (the installed code runs it in bfloat16, so do not
    # expect more than two or three digits). The default adjust_lr_fn="original"
    # also multiplies the step by sqrt(max(1, rows / cols)), which is 1 here.
    out["singular values of Muon's update"] = torch.linalg.svdvals(update)

    # --- Muon for matrices, AdamW for everything else (the documented recipe) ---
    model = nn.Sequential(nn.Linear(8, 16), nn.LayerNorm(16), nn.Linear(16, 2))
    matrices = [p for p in model.parameters() if p.ndim == 2]
    others = [p for p in model.parameters() if p.ndim != 2]
    optim_muon = torch.optim.Muon(matrices, lr=0.02, momentum=0.95)
    optim_adamw = torch.optim.AdamW(others, lr=3e-4, weight_decay=0.01)
    x = torch.randn(32, 8, generator=g)
    loss_before = float(model(x).square().mean().detach())
    with _one_thread():
        for _ in range(10):
            optim_muon.zero_grad()
            optim_adamw.zero_grad()
            model(x).square().mean().backward()
            optim_muon.step()
            optim_adamw.step()
    out["two optimizers, one model: parameters handled"] = {
        "Muon": len(matrices),
        "AdamW": len(others),
    }
    loss_after = float(model(x).square().mean().detach())
    out["loss before / after 10 steps"] = (loss_before, loss_after)

    # --- Adafactor: factored second moment ---
    matrix = nn.Parameter(torch.randn(rows, cols, generator=g))
    vector = nn.Parameter(torch.randn(cols, generator=g))
    adafactor = torch.optim.Adafactor([matrix, vector], lr=0.01)
    adam = torch.optim.Adam([matrix, vector], lr=0.01)
    (matrix.square().sum() + vector.square().sum()).backward()
    adafactor.step()
    adam.step()

    def state_shapes(optimizer: torch.optim.Optimizer, p: nn.Parameter) -> dict[str, tuple]:
        return {k: tuple(v.shape) for k, v in optimizer.state[p].items() if torch.is_tensor(v)}

    def state_numbers(optimizer: torch.optim.Optimizer) -> int:
        return sum(
            v.numel() for s in optimizer.state.values() for v in s.values() if torch.is_tensor(v)
        )

    out["Adafactor state for the matrix"] = state_shapes(adafactor, matrix)
    # A 1-D parameter cannot be factored, so it keeps a full `variance`.
    out["Adafactor state for the vector"] = state_shapes(adafactor, vector)
    out["Adam state for the matrix"] = state_shapes(adam, matrix)
    out["numbers stored: Adafactor"] = state_numbers(adafactor)
    out["numbers stored: Adam"] = state_numbers(adam)
    out["parameters"] = matrix.numel() + vector.numel()
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(muon_and_adafactor())
