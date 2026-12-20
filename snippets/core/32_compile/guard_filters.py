"""Guard filters: trading safety for speed

From torch-tour core/32, torch.compile. Runs on its own; needs torch.

Generated from src/torch_tour/core/t32_compile.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch._dynamo
import torch._inductor
from torch import nn

# A module-level constant that compiled code reads, used to show guards on globals.
SCALE = 2.0


def _recorder() -> tuple[list[torch.fx.GraphModule], Any]:
    """A backend that keeps every graph it is given and runs it unchanged.

    A backend is any callable `(GraphModule, example_inputs) -> callable`.
    Returning `gm.forward` means "run the captured graph as ordinary Python",
    which is exactly what backend="eager" does, so the number of graphs
    collected is the number of compilations.
    """
    graphs: list[torch.fx.GraphModule] = []

    def backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]):
        graphs.append(gm)
        return gm.forward

    return graphs, backend


def guard_filters() -> dict[str, Any]:
    """List the guards of one compiled module and what each *_unsafe filter drops."""
    entries: list[Any] = []

    class Scaled(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(4, 4)
            self.k = 3

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear(x) * self.k * SCALE

    def keep_everything(guard_entries: list[Any]) -> list[bool]:
        # A guard filter receives one entry per guard and answers keep or drop.
        entries.extend(guard_entries)
        return [True] * len(guard_entries)

    def stale_after_change(filter_fn: Any, change: str) -> dict[str, Any]:
        """Compile, change something the code depends on, and call again."""
        global SCALE
        graphs, backend = _recorder()
        model = Scaled()
        options = {"guard_filter_fn": filter_fn} if filter_fn else None
        compiled = torch.compile(model, backend=backend, options=options)
        x = torch.ones(1, 4)
        try:
            compiled(x)
            if change == "global SCALE":
                SCALE = 10.0
            else:
                model.k = 5
            after = compiled(x)
            return {
                "recompiled": len(graphs) == 2,
                "result still correct": torch.allclose(after, model(x)),
            }
        finally:
            SCALE = 2.0
            torch.compiler.reset()

    try:
        torch.compile(Scaled(), backend="eager", options={"guard_filter_fn": keep_everything})(
            torch.ones(1, 4)
        )
    finally:
        torch.compiler.reset()

    filters = {
        "skip_guard_on_inbuilt_nn_modules_unsafe": (
            torch.compiler.skip_guard_on_inbuilt_nn_modules_unsafe
        ),
        "skip_guard_on_all_nn_modules_unsafe": torch.compiler.skip_guard_on_all_nn_modules_unsafe,
        "skip_guard_on_globals_unsafe": torch.compiler.skip_guard_on_globals_unsafe,
        "keep_tensor_guards_unsafe": torch.compiler.keep_tensor_guards_unsafe,
        "keep_portable_guards_unsafe": torch.compiler.keep_portable_guards_unsafe,
        "skip_all_guards_unsafe": torch.compiler.skip_all_guards_unsafe,
    }
    kept = {}
    for name, fn in filters.items():
        verdicts = fn(entries)
        dropped = sorted(
            {e.guard_type for e, keep in zip(entries, verdicts, strict=True) if not keep}
        )
        kept[name] = {
            "kept": sum(verdicts),
            "of": len(entries),
            "guard types with drops": ", ".join(dropped),
        }
    return {
        "guards": [
            {"type": e.guard_type, "on": e.name or "(global state)", "is_global": e.is_global}
            for e in entries
        ],
        "filters": kept,
        "change a module attribute": {
            "default guards": stale_after_change(None, "attribute"),
            "skip_guard_on_all_nn_modules_unsafe": stale_after_change(
                torch.compiler.skip_guard_on_all_nn_modules_unsafe, "attribute"
            ),
        },
        "change a global": {
            "default guards": stale_after_change(None, "global SCALE"),
            "skip_guard_on_globals_unsafe": stale_after_change(
                torch.compiler.skip_guard_on_globals_unsafe, "global SCALE"
            ),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(guard_filters())
