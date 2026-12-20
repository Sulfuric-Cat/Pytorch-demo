"""Which optimizers accept complex parameters

From torch-tour core/09, Complex numbers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t09_complex.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def optimizer_support(steps: int = 200) -> list[dict[str, Any]]:
    """Run each optimizer on |w - target|^2 for a complex w and report where it ends."""
    target = 0.5 + 1.5j
    rows = []
    for name in (
        "SGD",
        "Adam",
        "AdamW",
        "NAdam",
        "RAdam",
        "Adamax",
        "RMSprop",
        "Rprop",
        "Adagrad",
        "Adadelta",
        "ASGD",
        "LBFGS",
        "SparseAdam",
        "Adafactor",
    ):
        w = torch.zeros(2, dtype=torch.complex64, requires_grad=True)
        row: dict[str, Any] = {"optimizer": name}
        try:
            opt = getattr(torch.optim, name)([w], lr=0.1)

            def closure(opt=opt, w=w) -> torch.Tensor:
                opt.zero_grad()
                loss = (w - target).abs().pow(2).sum()
                loss.backward()
                return loss

            for _ in range(steps):
                # Every optimizer accepts a closure; LBFGS requires one.
                opt.step(closure)
            row |= {
                "accepts complex": True,
                f"w after {steps} steps (target 0.5+1.5j)": complex(
                    round(w[0].real.item(), 3), round(w[0].imag.item(), 3)
                ),
                "error": "",
            }
        except (RuntimeError, ValueError) as err:
            row |= {
                "accepts complex": False,
                f"w after {steps} steps (target 0.5+1.5j)": None,
                "error": str(err).split(": ")[-1],
            }
        rows.append(row)
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(optimizer_support())
