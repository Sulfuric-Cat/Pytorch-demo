"""unflatten: get the module hierarchy back and swap a part

From torch-tour core/33, torch.export. Runs on its own; needs torch.

Generated from src/torch_tour/core/t33_export.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import io
import warnings
from typing import Any

import torch
from torch import nn
from torch.export.unflatten import FlatArgsAdapter


class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.linear(x))


class TwoStage(nn.Module):
    """An encoder submodule and a head, to show unflattening."""

    def __init__(self) -> None:
        super().__init__()
        self.enc = Encoder()
        self.head = nn.Linear(8, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.enc(x))


def _quiet() -> contextlib.ExitStack:
    """Silence stdout and stderr: export logs warnings and prints graphs on failure."""
    stack = contextlib.ExitStack()
    sink = io.StringIO()
    stack.enter_context(contextlib.redirect_stdout(sink))
    stack.enter_context(contextlib.redirect_stderr(sink))
    stack.enter_context(warnings.catch_warnings())
    warnings.simplefilter("ignore")
    return stack


def _error(err: BaseException, lines: int = 4, width: int = 240) -> str:
    """The start of a real error message, without the generic advice that follows."""
    kept = [
        line[:width]
        for line in str(err).strip().splitlines()
        if line.strip() and not line.startswith("The error above occurred")
    ][:lines]
    return f"{type(err).__name__}: " + "\n".join(kept)


class _DictArgs(FlatArgsAdapter):
    """Accepts a call with one dict where the program was exported with two tensors."""

    def __init__(self) -> None:
        self.calls = 0

    def adapt(
        self,
        target_spec: Any,
        input_spec: Any,
        input_args: list[Any],
        metadata: dict[str, Any] | None = None,
        obj: Any | None = None,
    ) -> list[Any]:
        # The flat list already holds the tensors in the right order here, so
        # there is nothing to reorder; a real adapter would fill in or drop
        # entries until the list matches target_spec.
        self.calls += 1
        return input_args


def unflatten_and_swap() -> dict[str, Any]:
    """torch.export.unflatten rebuilds submodules, which can then be replaced."""
    torch.manual_seed(0)
    model = TwoStage().eval()
    x = torch.randn(3, 4)
    ep = torch.export.export(model, (x,))
    tree = torch.export.unflatten(ep)
    is_unflattened = isinstance(tree, torch.export.UnflattenedModule)
    children = {name: type(child).__name__ for name, child in tree.named_children()}
    same = torch.allclose(tree(x), model(x))

    class Zeros(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.zeros(x.shape[0], 8)

    # The flat graph cannot be edited by module name; the unflattened one can.
    tree.enc = Zeros()
    swapped = torch.allclose(tree(x), model.head(torch.zeros(3, 8)))

    class Scaled(nn.Module):
        def forward(self, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
            return x * scale

    scale = torch.tensor(2.0)
    ep_scaled = torch.export.export(Scaled(), (x, scale))
    adapter = _DictArgs()
    adapted = torch.export.unflatten(ep_scaled, flat_args_adapter=adapter)
    # The mismatch is also printed to stdout before the adapter is asked.
    with _quiet():
        try:
            torch.export.unflatten(ep_scaled)({"x": x, "scale": scale})
            without = "ran"
        except Exception as err:
            without = _error(err, lines=1, width=120)
        out = adapted({"x": x, "scale": scale})
    return {
        "isinstance(tree, UnflattenedModule)": is_unflattened,
        "children": children,
        "unflattened equals original": same,
        "after swapping enc for zeros": swapped,
        "call with a different input structure, no adapter": without,
        "with a FlatArgsAdapter": f"adapt() called {adapter.calls} time(s)",
        "adapted result correct": torch.allclose(out, x * scale),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(unflatten_and_swap())
