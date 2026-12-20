"""The list of view ops

From torch-tour core/02, Storage, views, strides and memory layout. Runs on its own; needs torch.

Generated from src/torch_tour/core/t02_memory_layout.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def _shares(a: torch.Tensor, b: torch.Tensor) -> bool:
    """True when both tensors are headers over the same storage."""
    # Comparing the storages' addresses is the public way to ask this question.
    # `a.data_ptr()` would not do: a slice starts at a different address although
    # it lives in the same buffer.
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def _view_ops() -> dict[str, Any]:
    """Every op on the "Tensor Views" docs page, as name -> function of a (2, 3, 4) tensor."""
    return {
        "basic indexing x[0, 1:, ::2]": lambda x: x[0, 1:, ::2],
        "adjoint": lambda x: torch.adjoint(x),
        "as_strided": lambda x: torch.as_strided(x, (2, 2), (1, 2)),
        "detach": lambda x: torch.detach(x),
        "diagonal": lambda x: torch.diagonal(x, dim1=1, dim2=2),
        "expand": lambda x: x[:, :1].expand(2, 3, 4),
        "expand_as": lambda x: x[:, :1].expand_as(x),
        "movedim": lambda x: torch.movedim(x, 0, -1),
        "narrow": lambda x: torch.narrow(x, 2, 1, 2),
        "permute": lambda x: torch.permute(x, (2, 0, 1)),
        "select": lambda x: torch.select(x, 1, 0),
        "squeeze": lambda x: torch.squeeze(x[:1]),
        "swapaxes": lambda x: torch.swapaxes(x, 0, 2),
        "swapdims": lambda x: torch.swapdims(x, 0, 2),
        "t": lambda x: torch.t(x[0]),
        "T": lambda x: x[0].T,
        "H": lambda x: x[0].H,
        "mT": lambda x: x.mT,
        "mH": lambda x: x.mH,
        "transpose": lambda x: torch.transpose(x, 0, 1),
        "unbind": lambda x: torch.unbind(x, 0)[1],
        "unfold": lambda x: x.unfold(2, 2, 1),
        "unsqueeze": lambda x: torch.unsqueeze(x, 1),
        "view": lambda x: x.view(6, 4),
        "view_as": lambda x: x.view_as(torch.empty(4, 6)),
        "unflatten": lambda x: torch.unflatten(x, 2, (2, 2)),
        "split": lambda x: torch.split(x, 2, dim=2)[1],
        "chunk": lambda x: torch.chunk(x, 2, dim=2)[1],
        "tensor_split": lambda x: torch.tensor_split(x, 3, dim=2)[1],
        "hsplit": lambda x: torch.hsplit(x, [1])[1],
        "vsplit": lambda x: torch.vsplit(x, 2)[1],
        "dsplit": lambda x: torch.dsplit(x, 2)[1],
        # These three return a view when the layout allows it and a copy otherwise.
        "flatten (contiguous input)": lambda x: torch.flatten(x),
        "reshape (contiguous input)": lambda x: torch.reshape(x, (4, 6)),
        "reshape (transposed input)": lambda x: torch.reshape(x.mT, (4, 6)),
        "reshape_as (contiguous input)": lambda x: x.reshape_as(torch.empty(4, 6)),
        # For contrast: operations that always allocate.
        "clone": lambda x: torch.clone(x),
        "contiguous (transposed input)": lambda x: x.mT.contiguous(),
        "advanced indexing x[[0, 1]]": lambda x: x[[0, 1]],
        "boolean mask x[x > 5]": lambda x: x[x > 5],
        "flip": lambda x: torch.flip(x, (0,)),
        "repeat": lambda x: x.repeat(2, 1, 1),
    }


def view_ops_table() -> list[dict[str, Any]]:
    """Run every op the "Tensor Views" page lists and test whether it shares storage.

    The test is a write: change the result in place and look at the source.
    The last rows are common operations that are *not* views, for contrast.
    """
    rows = []
    for name, op in _view_ops().items():
        x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        before = x.clone()
        result = op(x)
        shares = _shares(result, x)
        # Write a single element, so the test changes exactly one storage slot
        # even for views whose elements overlap in memory (expand, unfold).
        result[(0,) * result.ndim] = -1.0
        rows.append(
            {
                "op": name,
                "result shape": tuple(result.shape),
                "shares storage": shares,
                "write shows in source": not torch.equal(x, before),
                "result is contiguous": result.is_contiguous(),
            }
        )
    # Complex tensors: real, imag and view_as_real are views onto the same pairs of floats.
    z = torch.complex(torch.ones(3), torch.zeros(3))
    for name, part in {
        "z.real": z.real,
        "z.imag": z.imag,
        "view_as_real(z)": torch.view_as_real(z),
    }.items():
        part.fill_(7.0)
        rows.append(
            {
                "op": name,
                "result shape": tuple(part.shape),
                "shares storage": _shares(part, z),
                "write shows in source": bool((z.real == 7).all() or (z.imag == 7).all()),
                "result is contiguous": part.is_contiguous(),
            }
        )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(view_ops_table())
