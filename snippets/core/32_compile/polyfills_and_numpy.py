"""Teaching the compiler new functions: substitute_in_graph and wrap_numpy

From torch-tour core/32, torch.compile. Runs on its own; needs numpy, torch.

Generated from src/torch_tour/core/t32_compile.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import zlib
from typing import Any

import numpy as np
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


def _adler32_polyfill(data: bytes, value: int = 1, /) -> int:
    """zlib.adler32 in pure Python, for Dynamo to trace instead of the C function."""
    a, b = value & 0xFFFF, (value >> 16) & 0xFFFF
    for byte in data:
        a = (a + byte) % 65521
        b = (b + a) % 65521
    return (b << 16) | a


def polyfills_and_numpy(n: int = 6) -> dict[str, Any]:
    """Give Dynamo a Python stand-in for a C function, and compile a NumPy function."""
    try:
        # A polyfill is used only while tracing; ordinary calls still reach the C
        # function. Registration is permanent for the process and a second one
        # raises ValueError, which happens when a notebook cell is run again.
        torch.compiler.substitute_in_graph(zlib.adler32, can_constant_fold_through=True)(
            _adler32_polyfill
        )
        registered = "registered now"
    except ValueError:
        registered = "already registered in this process"

    def uses_c_function(x: torch.Tensor) -> torch.Tensor:
        return x + zlib.adler32(b"abc") % 7

    @torch.compiler.wrap_numpy
    def sum_of_squares(a: np.ndarray) -> np.ndarray:
        return np.sum(a * a)

    graphs, backend = _recorder()
    x = torch.arange(n, dtype=torch.float32, requires_grad=True)
    try:
        # fullgraph=True proves there is no graph break left.
        out = torch.compile(uses_c_function, backend=backend, fullgraph=True)(torch.ones(2))
        # Under torch.compile the NumPy calls are traced as tensor operations,
        # which is what makes them differentiable and able to run on a GPU.
        total = torch.compile(sum_of_squares, backend="aot_eager", fullgraph=True)(x)
        total.backward()
        try:
            sum_of_squares(x)
            eager = "ran"
        except RuntimeError as err:
            eager = _first_lines(err, lines=1)
    finally:
        torch.compiler.reset()
    return {
        "polyfill": registered,
        "polyfill agrees with zlib": _adler32_polyfill(b"abc") == zlib.adler32(b"abc"),
        "compiled x + adler32(b'abc') % 7": out.tolist(),
        # The checksum was computed while tracing and folded into a constant.
        "graph code": graphs[0].code.strip(),
        "wrap_numpy: sum(a*a)": total.item(),
        "gradient through NumPy code": x.grad.tolist(),
        "wrap_numpy without torch.compile": eager,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(polyfills_and_numpy())
