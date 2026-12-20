"""What weights_only=True accepts

From torch-tour core/13, Serialization and interop. Runs on its own; needs numpy, torch.

Generated from src/torch_tour/core/t13_serialization.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import collections
import enum
import io
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

SER = torch.serialization


@dataclass
class RunConfig:
    """A custom class stored in a checkpoint; weights_only=True refuses it until allowlisted."""

    lr: float = 0.1
    epochs: int = 3


class Phase(enum.Enum):
    TRAIN = "train"
    EVAL = "eval"


def _save_bytes(obj: Any) -> io.BytesIO:
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    buffer.seek(0)
    return buffer


def _unsafe(obj: Any) -> list[str]:
    return SER.get_unsafe_globals_in_checkpoint(_save_bytes(obj))


def weights_only_table() -> list[dict[str, Any]]:
    """Save one object of each kind and load it back with the default `weights_only=True`.

    Since 2.6 the default unpickler only rebuilds tensors, containers and
    primitive types and never imports anything. Everything else must be
    allowlisted (next demo) or loaded with `weights_only=False`, which runs
    arbitrary pickle code: only for files you trust. In 2.15 nested tensors
    were taken off the default allowlist.
    """
    with warnings.catch_warnings():
        # Strided nested tensors and MaskedTensor warn that they are prototypes,
        # sparse CSR that it is beta, and loading sparse tensors that their
        # indices are being validated (a safety check of weights_only=True).
        warnings.filterwarnings("ignore", message=".*prototype stage.*")
        warnings.filterwarnings("ignore", message=".*Sparse CSR tensor support is in beta.*")
        warnings.filterwarnings("ignore", message=".*Validating sparse tensor invariants.*")
        cases: dict[str, Any] = {
            "tensor, dict, list, tuple": {"w": torch.ones(2), "list": [1, (2, 3)]},
            "OrderedDict (a state_dict)": collections.OrderedDict(a=torch.ones(1)),
            "int, float, complex, str, bytes, None, bool, set": (
                1,
                2.0,
                1j,
                "s",
                b"b",
                None,
                True,
                {1},
            ),
            "torch.dtype, torch.device, torch.Size": (
                torch.float16,
                torch.device("cpu"),
                torch.Size([2]),
            ),
            "nn.Parameter": nn.Parameter(torch.ones(2)),
            "bfloat16, float8, complex64, uint16 tensors": (
                torch.ones(1, dtype=torch.bfloat16),
                torch.ones(1, dtype=torch.float8_e4m3fn),
                torch.ones(1, dtype=torch.complex64),
                torch.ones(1, dtype=torch.uint16),
            ),
            "sparse COO and CSR tensors": (torch.eye(2).to_sparse(), torch.eye(2).to_sparse_csr()),
            "slice, range": (slice(1, 2), range(3)),
            "nested tensor, jagged layout": torch.nested.nested_tensor(
                [torch.ones(2), torch.ones(3)], layout=torch.jagged
            ),
            "nested tensor, strided layout": torch.nested.nested_tensor(
                [torch.ones(2), torch.ones(3)]
            ),
            "MaskedTensor": torch.masked.masked_tensor(torch.ones(2), torch.tensor([True, False])),
            "numpy array": np.ones(2),
            "dataclass instance": RunConfig(),
            "Enum member": Phase.TRAIN,
            "whole nn.Module": nn.Linear(2, 2),
            "a function": torch.relu,
        }
        rows = []
        for kind, obj in cases.items():
            try:
                torch.load(_save_bytes(obj))
                result = "loads"
            except Exception as err:  # the unpickler raises pickle.UnpicklingError
                result = type(err).__name__
            rows.append(
                {
                    "object": kind,
                    "weights_only=True": result,
                    "get_unsafe_globals_in_checkpoint": ", ".join(_unsafe(obj)) or "(none)",
                }
            )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(weights_only_table())
