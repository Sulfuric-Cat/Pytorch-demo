"""The functional optimizer API (new in 2.15)

From torch-tour core/26, Optimizers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t26_optimizers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.optim import functional as optim_functional


def functional_calls() -> dict[str, tuple[type[torch.optim.Optimizer], dict[str, Any], Callable]]:
    """For every algorithm: its class, the options used, and the matching functional call.

    Each function receives the parameters, their gradients and one state dict
    per parameter (the layout `Optimizer.state` uses), and shows which state
    tensors the algorithm needs and in what order the functional API takes them.
    """
    f = optim_functional
    o = torch.optim

    def col(states: list[dict], key: str) -> list[Any]:
        return [state.get(key) for state in states]

    lr = 0.01
    return {
        "sgd": (
            o.SGD,
            {"lr": lr, "momentum": 0.9},
            lambda p, g, s: f.sgd(
                p,
                g,
                col(s, "momentum_buffer"),
                weight_decay=0.0,
                momentum=0.9,
                lr=lr,
                dampening=0.0,
                nesterov=False,
                maximize=False,
            ),
        ),
        "adam": (
            o.Adam,
            {"lr": lr},
            lambda p, g, s: f.adam(
                p,
                g,
                col(s, "exp_avg"),
                col(s, "exp_avg_sq"),
                [],  # max_exp_avg_sqs is only read when amsgrad=True
                col(s, "step"),
                amsgrad=False,
                beta1=0.9,
                beta2=0.999,
                lr=lr,
                weight_decay=0.0,
                eps=1e-8,
                maximize=False,
            ),
        ),
        "adamw": (
            o.AdamW,
            {"lr": lr, "weight_decay": 0.01},
            lambda p, g, s: f.adamw(
                p,
                g,
                col(s, "exp_avg"),
                col(s, "exp_avg_sq"),
                [],
                col(s, "step"),
                amsgrad=False,
                beta1=0.9,
                beta2=0.999,
                lr=lr,
                weight_decay=0.01,
                eps=1e-8,
                maximize=False,
            ),
        ),
        "adamax": (
            o.Adamax,
            {"lr": lr},
            lambda p, g, s: f.adamax(
                p,
                g,
                col(s, "exp_avg"),
                col(s, "exp_inf"),
                col(s, "step"),
                eps=1e-8,
                beta1=0.9,
                beta2=0.999,
                lr=lr,
                weight_decay=0.0,
            ),
        ),
        "nadam": (
            o.NAdam,
            {"lr": lr},
            lambda p, g, s: f.nadam(
                p,
                g,
                col(s, "exp_avg"),
                col(s, "exp_avg_sq"),
                col(s, "mu_product"),
                col(s, "step"),
                beta1=0.9,
                beta2=0.999,
                lr=lr,
                weight_decay=0.0,
                momentum_decay=0.004,
                eps=1e-8,
            ),
        ),
        "radam": (
            o.RAdam,
            {"lr": lr},
            lambda p, g, s: f.radam(
                p,
                g,
                col(s, "exp_avg"),
                col(s, "exp_avg_sq"),
                col(s, "step"),
                beta1=0.9,
                beta2=0.999,
                lr=lr,
                weight_decay=0.0,
                eps=1e-8,
            ),
        ),
        "adagrad": (
            o.Adagrad,
            {"lr": lr},
            lambda p, g, s: f.adagrad(
                p,
                g,
                col(s, "sum"),
                col(s, "step"),
                lr=lr,
                weight_decay=0.0,
                lr_decay=0.0,
                eps=1e-10,
                maximize=False,
            ),
        ),
        "adadelta": (
            o.Adadelta,
            {"lr": 1.0},
            lambda p, g, s: f.adadelta(
                p,
                g,
                col(s, "square_avg"),
                col(s, "acc_delta"),
                col(s, "step"),
                lr=1.0,
                rho=0.9,
                eps=1e-6,
                weight_decay=0.0,
                maximize=False,
            ),
        ),
        "rmsprop": (
            o.RMSprop,
            {"lr": lr, "momentum": 0.9, "centered": True},
            lambda p, g, s: f.rmsprop(
                p,
                g,
                col(s, "square_avg"),
                col(s, "grad_avg"),
                col(s, "momentum_buffer"),
                col(s, "step"),
                lr=lr,
                alpha=0.99,
                eps=1e-8,
                weight_decay=0.0,
                momentum=0.9,
                centered=True,
            ),
        ),
        "rprop": (
            o.Rprop,
            {"lr": lr},
            lambda p, g, s: f.rprop(
                p,
                g,
                col(s, "prev"),
                col(s, "step_size"),
                col(s, "step"),
                step_size_min=1e-6,
                step_size_max=50,
                etaminus=0.5,
                etaplus=1.2,
            ),
        ),
        "asgd": (
            o.ASGD,
            {"lr": lr},
            lambda p, g, s: f.asgd(
                p,
                g,
                col(s, "ax"),
                col(s, "mu"),
                col(s, "eta"),
                col(s, "step"),
                lambd=1e-4,
                lr=lr,
                t0=1e6,
                alpha=0.75,
                weight_decay=0.0,
            ),
        ),
        "adafactor": (
            o.Adafactor,
            {"lr": lr},
            lambda p, g, s: f.adafactor(
                p,
                g,
                # A matrix has row_var and col_var, a vector has variance; the
                # entry that does not apply is None.
                col(s, "row_var"),
                col(s, "col_var"),
                col(s, "variance"),
                col(s, "step"),
                d=1.0,
                lr=lr,
                beta2_decay=-0.8,
                weight_decay=0.0,
                eps1=None,
                eps2=1e-3,
                maximize=False,
            ),
        ),
        "muon": (
            o.Muon,
            {"lr": lr},
            lambda p, g, s: f.muon(
                p,
                g,
                col(s, "momentum_buffer"),
                lr=lr,
                weight_decay=0.1,
                momentum=0.95,
                nesterov=True,
                ns_coefficients=(3.4445, -4.775, 2.0315),
                ns_steps=5,
                eps=1e-7,
                adjust_lr_fn=None,
                has_complex=False,
            ),
        ),
        "sparse_adam": (
            o.SparseAdam,
            {"lr": lr},
            lambda p, g, s: f.sparse_adam(
                p,
                g,
                col(s, "exp_avg"),
                col(s, "exp_avg_sq"),
                # The one functional API whose step counter is a Python int, so
                # the caller has to advance it.
                [state["step"] + 1 for state in s],
                eps=1e-8,
                beta1=0.9,
                beta2=0.999,
                lr=lr,
                maximize=False,
            ),
        ),
    }


def functional_api() -> dict[str, Any]:
    """torch.optim.functional: the update rules as functions over explicit state.

    The classes own their state and read `.grad`; the functions take lists of
    parameters, gradients and state tensors and update them in place. That is
    what you want when a system applies gradients it received from elsewhere, or
    stores state in a custom way. Each function is checked here against two
    steps of its class.
    """
    g = torch.Generator().manual_seed(0)
    rows = []
    for name, (cls, options, call) in functional_calls().items():
        # Muon takes matrices only; every other algorithm also gets a vector.
        shapes = [(4, 3)] if name == "muon" else [(4, 3), (5,)]
        params = [nn.Parameter(torch.randn(shape, generator=g)) for shape in shapes]
        grads = [[torch.randn(shape, generator=g) for shape in shapes] for _ in range(2)]
        if name == "sparse_adam":
            grads = [[t.to_sparse() for t in step] for step in grads]

        optimizer = cls(params, **options)
        for p, grad in zip(params, grads[0], strict=True):
            p.grad = grad.clone()
        optimizer.step()

        # Snapshot after step 1: the class has created the state, which is the
        # one thing the functional API leaves entirely to the caller.
        twins = [p.detach().clone() for p in params]
        states = [
            {k: (v.clone() if torch.is_tensor(v) else v) for k, v in optimizer.state[p].items()}
            for p in params
        ]

        for p, grad in zip(params, grads[1], strict=True):
            p.grad = grad.clone()
        optimizer.step()
        # Functional updates modify their arguments in place and are not meant
        # to be recorded by autograd.
        with torch.no_grad():
            call(twins, [t.clone() for t in grads[1]], states)

        difference = max(
            float((p.detach() - t).abs().max()) for p, t in zip(params, twins, strict=True)
        )
        rows.append(
            {
                "functional": f"torch.optim.functional.{name}",
                "class": cls.__name__,
                "state per parameter": ", ".join(k for k in states[0]),
                "max |class - functional| after step 2": difference,
            }
        )
    return {
        "rows": rows,
        "LBFGS": "has no functional form: its update is tied to repeated closure calls",
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(functional_api())
