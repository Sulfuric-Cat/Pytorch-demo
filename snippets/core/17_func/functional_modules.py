"""functional_call: a module as a function of its parameters

From torch-tour core/17, torch.func transforms. Runs on its own; needs torch.

Generated from src/torch_tour/core/t17_func.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.func import functional_call, grad


def _error(fn: Callable[[], Any]) -> str:
    """Call `fn` and return the error it raises as text, exactly as torch words it."""
    try:
        fn()
    except Exception as err:
        return f"{type(err).__name__}: {err}"
    return "no error"


def functional_modules() -> dict[str, Any]:
    """Run a module with parameters you pass in, without touching the module.

    Transforms differentiate functions with respect to their arguments, but a
    module hides its parameters inside itself. `functional_call(module, params,
    args)` makes them an argument.
    """
    torch.manual_seed(0)
    model = nn.Linear(3, 2)
    x = torch.tensor([1.0, 2.0, 3.0])
    params = {name: p.detach() for name, p in model.named_parameters()}
    zeros = {name: torch.zeros_like(p) for name, p in params.items()}

    def loss(p: dict[str, torch.Tensor], inp: torch.Tensor) -> torch.Tensor:
        return functional_call(model, p, (inp,)).pow(2).sum()

    grads = grad(loss)(params, x)
    model(x).pow(2).sum().backward()

    class Tied(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.first = nn.Linear(2, 2, bias=False)
            self.second = nn.Linear(2, 2, bias=False)
            # One Parameter under two names, as in an embedding shared with
            # the output layer of a language model.
            self.second.weight = self.first.weight

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return self.first(inp) + self.second(inp)

    tied = Tied()
    new_first = {"first.weight": torch.eye(2)}
    both = {"first.weight": torch.eye(2), "second.weight": torch.zeros(2, 2)}
    ones = torch.ones(2)
    return {
        "with the module's own parameters": functional_call(model, params, (x,)),
        "model(x)": model(x).detach(),
        "with zeros for every parameter": functional_call(model, zeros, (x,)),
        "the module itself is unchanged": bool(model.weight.abs().sum() > 0),
        # Several dicts are merged, e.g. parameters and buffers kept apart.
        "two dicts (weight from one, bias from the other)": functional_call(
            model, ({"weight": zeros["weight"]}, {"bias": torch.ones(2)}), (x,)
        ),
        "grad w.r.t. the dict has the same keys": sorted(grads),
        "... and equals .backward()": bool(torch.allclose(grads["weight"], model.weight.grad)),
        "strict=True with a wrong key": _error(
            lambda: functional_call(
                model, {"weight": zeros["weight"], "oops": x}, (x,), strict=True
            )
        ),
        # tie_weights=True (default): a tied weight stays tied, so replacing
        # first.weight replaces second.weight too: eye·1 + eye·1 = 2.
        "tied weights, new first.weight, tie_weights=True": functional_call(
            tied, new_first, (ones,)
        ),
        # False: only the name that was given changes; `second` keeps the old one.
        "... differs from that with tie_weights=False": not torch.equal(
            functional_call(tied, new_first, (ones,), tie_weights=False),
            functional_call(tied, new_first, (ones,)),
        ),
        "different values for both tied names": _error(
            lambda: functional_call(tied, both, (ones,))
        ),
        "... with tie_weights=False (eye·1 + 0·1)": functional_call(
            tied, both, (ones,), tie_weights=False
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(functional_modules())
