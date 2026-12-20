"""ModuleValidator: what fix replaces and why

From torch-tour opacus/04, Validation, DP layers and memory. Runs on its own; needs opacus, torch.

Generated from src/torch_tour/ecosystem/opacus/t04_validation_layers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Iterator
from typing import Any

import opacus
import opacus.validators as validators
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@contextlib.contextmanager
def quiet() -> Iterator[None]:
    """Silence Opacus's UserWarnings inside the block.

    Opacus warns that secure_mode is off (the default random generator is
    not cryptographically secure, fine for study but not for deployment) and
    about other informational matters on every make_private call.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        yield


def new_engine(accountant: str = "prv") -> Any:
    """A PrivacyEngine, created without its secure_mode warning."""
    with quiet():
        return opacus.PrivacyEngine(accountant=accountant)


class NeedsFixing(nn.Module):
    """A model Opacus cannot train as written: batch norm and a fused LSTM."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 4, 3, padding=1)
        self.norm = nn.BatchNorm2d(4)
        self.rnn = nn.LSTM(4, 8, batch_first=True)
        self.head = nn.Linear(8, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.norm(self.conv(x)))  # (N, 4, H, W)
        seq = h.mean(2).transpose(1, 2)  # rows of the image as a sequence (N, W, 4)
        out, _ = self.rnn(seq)
        return self.head(out[:, -1])


def validate_and_fix() -> dict[str, Any]:
    """Validate a model, read the reasons, fix it, validate again.

    `validate(strict=False)` returns a list of errors instead of raising.
    `fix` returns a new model: BatchNorm becomes GroupNorm (normalising each
    example on its own) and nn.LSTM becomes DPLSTM (the same computation
    built from Linear layers that the per-sample hooks understand).
    PrivacyEngine exposes the same checks as is_compatible and
    get_compatible_module.
    """
    torch.manual_seed(0)
    model = NeedsFixing()
    with quiet():
        # strict=True would raise on the first problem; False lists them all.
        errors = validators.ModuleValidator.validate(model, strict=False)
        fixed = validators.ModuleValidator.fix(model)
        fixed_too = validators.ModuleValidator.fix_and_validate(NeedsFixing())
        compatible = opacus.PrivacyEngine.get_compatible_module(NeedsFixing())
        x = torch.rand(4, 1, 8, 8)
        out_shape = tuple(fixed(x).shape)
    return {
        "errors": [{"error": type(e).__name__, "message": str(e)[:300]} for e in errors],
        "is_valid before": validators.ModuleValidator.is_valid(model),
        "is_valid after fix": validators.ModuleValidator.is_valid(fixed),
        "PrivacyEngine.is_compatible before": new_engine().is_compatible(
            module=model,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
            data_loader=DataLoader(TensorDataset(torch.zeros(4, 1, 8, 8)), batch_size=2),
        ),
        "replaced modules": {
            name: f"{type(getattr(model, name)).__name__} -> {type(getattr(fixed, name)).__name__}"
            for name in ("norm", "rnn")
        },
        "fixed model output shape": out_shape,
        "fix_and_validate result is valid": validators.ModuleValidator.is_valid(fixed_too),
        "get_compatible_module result is valid": validators.ModuleValidator.is_valid(compatible),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(validate_and_fix())
