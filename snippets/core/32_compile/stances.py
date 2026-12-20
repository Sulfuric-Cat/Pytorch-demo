"""Compiler stances

From torch-tour core/32, torch.compile. Runs on its own; needs torch.

Generated from src/torch_tour/core/t32_compile.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch._dynamo
import torch._inductor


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


def _first_lines(err: BaseException, lines: int = 6, width: int = 200, sep: str = "\n") -> str:
    """The start of a real error message, short enough to read in a table."""
    kept = [line[:width] for line in str(err).strip().splitlines() if line.strip()][:lines]
    return f"{type(err).__name__}: " + sep.join(kept)


def stances() -> list[dict[str, Any]]:
    """torch.compiler.set_stance changes what compiled functions do, without editing them."""
    rows = []

    def trial(stance: str, sizes: list[int], warm: bool) -> None:
        graphs, backend = _recorder()

        @torch.compile(backend=backend)
        def f(x: torch.Tensor) -> torch.Tensor:
            return x.sin() + 1

        outcome = "ran"
        try:
            if warm:
                f(torch.ones(3))  # compile once for size 3 under the default stance
            warm_count = len(graphs)
            with torch.compiler.set_stance(stance):
                for size in sizes:
                    f(torch.ones(size))
        except RuntimeError as err:
            outcome = _first_lines(err, lines=1).split(" filename")[0]
        finally:
            torch.compiler.reset()
        rows.append(
            {
                "stance": stance,
                "compiled before": warm_count,
                "then called with sizes": str(sizes),
                "new compilations": len(graphs) - warm_count,
                "outcome": outcome,
            }
        )

    trial("default", [3, 4], warm=True)
    # Ignore torch.compile entirely: useful to rule the compiler out when debugging.
    trial("force_eager", [3, 4], warm=True)
    # Reuse what exists, never compile more: bounds latency in a serving process.
    trial("eager_on_recompile", [3, 4], warm=True)
    # Turn an unexpected recompile into an error, for tests.
    trial("fail_on_recompile", [3, 4], warm=True)
    # Run the first call eagerly, so the first compile already knows what varies.
    trial("eager_then_compile", [3, 4, 5, 6], warm=False)
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(stances())
