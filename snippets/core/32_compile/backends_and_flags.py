"""Backends, modes and where am I running

From torch-tour core/32, torch.compile. Runs on its own; needs torch.

Generated from src/torch_tour/core/t32_compile.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch._dynamo
import torch._inductor
from torch import nn


def backends_and_flags() -> dict[str, Any]:
    """The registered backends, the default one, the mode presets and the is_* flags."""
    seen: dict[str, tuple[bool, bool, bool]] = {}

    class Probe(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # These flags are read while tracing, so a branch on them is free at
            # run time: only the taken side ends up in the graph.
            flags = (
                torch.compiler.is_compiling(),
                torch.compiler.is_dynamo_compiling(),
                torch.compiler.is_exporting(),
            )
            seen[self.label] = flags
            return x + 1

    def flags_under(label: str, run: Any) -> None:
        probe = Probe()
        probe.label = label
        run(probe)

    x = torch.zeros(2)
    saved = torch.compiler.get_default_backend()
    try:
        flags_under("plain call", lambda m: m(x))
        flags_under("torch.compile", lambda m: torch.compile(m, backend="eager")(x))
        flags_under("torch.export.export", lambda m: torch.export.export(m, (x,)))
        # The default backend is process-wide; a string or a callable is accepted.
        torch.compiler.set_default_backend("eager")
        changed = torch.compiler.get_default_backend()
    finally:
        torch.compiler.set_default_backend(saved)
        torch.compiler.reset()
    return {
        "list_backends()": torch.compiler.list_backends(),
        # Passing None also lists the debugging backends such as eager and aot_eager.
        "list_backends(None), debugging ones": [
            name for name in torch.compiler.list_backends(None) if "eager" in name
        ],
        "default backend": str(saved),
        "after set_default_backend('eager')": str(changed),
        "flags (is_compiling, is_dynamo_compiling, is_exporting)": seen,
        # A mode is a named preset of inductor options; options= sets them one by one.
        "modes": {k: str(v) for k, v in torch._inductor.list_mode_options().items()},
        "number of inductor options": len(torch._inductor.list_options()),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(backends_and_flags())
