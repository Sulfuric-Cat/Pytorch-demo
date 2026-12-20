"""infer_schema: from type hints to a schema string

From torch-tour core/38, Custom operators and `__torch_function__`. Runs on its own; needs torch.

Generated from src/torch_tour/core/t38_custom_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor


def _error(err: BaseException, width: int = 220) -> str:
    lines = [line for line in str(err).strip().splitlines() if line.strip()]
    first = lines[0] if lines else ""
    return f"{type(err).__name__}: {first[:width]}"


def schemas() -> list[dict[str, str]]:
    """What each Python annotation becomes in the operator schema."""

    def plain(x: Tensor, scale: float = 1.0) -> Tensor: ...

    def ints_and_lists(x: Tensor, n: int, dims: list[int], flags: list[bool]) -> Tensor: ...

    def optional(x: Tensor, bias: Tensor | None = None, name: str = "a") -> Tensor: ...

    def two_outputs(x: Tensor) -> tuple[Tensor, Tensor]: ...

    def writes_out(x: Tensor, out: Tensor) -> None: ...

    def devices_and_dtypes(x: Tensor, device: torch.device, dtype: torch.dtype) -> Tensor: ...

    cases: list[tuple[str, Callable[..., Any], Any]] = [
        ("Tensor and float with a default", plain, ()),
        ("int, list[int], list[bool]", ints_and_lists, ()),
        ("Optional tensor and a str", optional, ()),
        ("two outputs", two_outputs, ()),
        # A mutated argument gets an alias annotation (a1!): "writes to its input".
        ("mutates 'out', returns None", writes_out, {"out"}),
        ("torch.device and torch.dtype", devices_and_dtypes, ()),
    ]
    rows = [
        {
            "case": label,
            "Python signature": str(inspect.signature(fn)).replace("torch.", ""),
            "infer_schema": torch.library.infer_schema(fn, mutates_args=mutates, op_name="f"),
        }
        for label, fn, mutates in cases
    ]

    def untyped(x, y):
        return x

    try:
        torch.library.infer_schema(untyped, mutates_args=())
        failure = "inferred"
    except ValueError as err:
        failure = _error(err)
    rows.append({"case": "no annotations", "Python signature": "(x, y)", "infer_schema": failure})
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(schemas())
