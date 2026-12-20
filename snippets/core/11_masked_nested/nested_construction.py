"""Building nested tensors: layouts and constructors

From torch-tour core/11, Masked and nested tensors. Runs on its own; needs torch.

Generated from src/torch_tour/core/t11_masked_nested.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch


@contextmanager
def _quiet() -> Iterator[None]:
    """Mute the prototype warnings of torch.masked and strided nested tensors.

    MaskedTensor warns on every construction, and every operation constructs
    a new one, so a single demo would print dozens of identical lines. The
    warning filters are restored on exit.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*prototype stage.*", category=UserWarning)
        warnings.filterwarnings("ignore", message=".*not recommended to create a MaskedTensor.*")
        # Unsupported ops warn before they raise; the demos report the error itself.
        warnings.filterwarnings("ignore", message=".*not implemented in __torch_dispatch__.*")
        yield


def _ragged(lengths: list[int], features: int, seed: int = 0) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(n, features, generator=g) for n in lengths]


def nested_construction(lengths: tuple[int, ...] = (3, 5, 2), features: int = 4) -> dict[str, Any]:
    """Three sequences of different length as one tensor, built four ways.

    The jagged layout ("NJT") stores all rows back to back in one `values`
    tensor plus an `offsets` vector saying where each sequence starts. It
    allows one ragged dimension and is the layout the docs recommend.
    The older strided layout allows several ragged dimensions but supports
    fewer operations and warns that it is a prototype.
    """
    seqs = _ragged(list(lengths), features)
    nested = torch.nested
    # nested_tensor copies the list into one packed buffer.
    nt = nested.nested_tensor(seqs, layout=torch.jagged)
    out: dict[str, Any] = {
        "lengths": list(lengths),
        "nt.shape  (j1 is the symbolic ragged size)": str(nt.shape),
        "nt.layout, nt.is_nested": (str(nt.layout), nt.is_nested),
        "nt.values().shape  (rows packed back to back)": tuple(nt.values().shape),
        "nt.offsets()": nt.offsets(),
        "nt.dim()": nt.dim(),
        # unbind returns views of the packed buffer, one per sequence.
        "shapes from nt.unbind()": [tuple(t.shape) for t in nt.unbind()],
        "unbind()[0] is a view of values()": nt.unbind()[0].data_ptr() == nt.values().data_ptr(),
        "nested_tensor copied the inputs": nt.values().data_ptr() != seqs[0].data_ptr(),
    }

    # From the packed parts directly: values and offsets, no copy.
    values = torch.cat(seqs)
    offsets = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()])
    from_parts = nested.nested_tensor_from_jagged(values, offsets=offsets)
    out["nested_tensor_from_jagged shares values"] = (
        from_parts.values().data_ptr() == values.data_ptr()
    )
    # offsets and lengths together describe a tensor with holes: each
    # sequence starts at its offset but uses only `lengths` rows of it.
    holes = nested.nested_tensor_from_jagged(
        torch.arange(12.0).reshape(6, 2),
        offsets=torch.tensor([0, 2, 3, 6]),
        lengths=torch.tensor([1, 1, 2]),
    )
    out["with holes: offsets [0, 2, 3, 6], lengths [1, 1, 2]"] = [
        t.tolist() for t in holes.unbind()
    ]
    try:
        nested.to_padded_tensor(holes, 0.0)
    except RuntimeError as err:
        out["to_padded_tensor(with holes)"] = "RuntimeError: " + str(err)

    # as_nested_tensor on a dense tensor treats dim 0 as the batch and reuses
    # its memory: every "sequence" has the same length.
    dense = torch.randn(2, 3)
    as_nt = nested.as_nested_tensor(dense, layout=torch.jagged)
    out["as_nested_tensor(dense (2, 3)).shape"] = str(as_nt.shape)
    out["as_nested_tensor(dense) shares memory"] = as_nt.values().data_ptr() == dense.data_ptr()

    with _quiet():
        strided = nested.nested_tensor(seqs)
        two_ragged = nested.nested_tensor([torch.zeros(2, 3), torch.zeros(4, 5)])
    out["default layout"] = str(strided.layout)
    try:
        out["strided.shape"] = str(strided.shape)
    except RuntimeError as err:
        # A strided nested tensor has no single shape to report, only sizes.
        out["strided.shape"] = "RuntimeError: " + str(err)[:60]
    out["strided.size(0)"] = strided.size(0)
    out["strided layout, two ragged dims: shapes"] = [tuple(t.shape) for t in two_ragged.unbind()]
    for name, call in {
        "jagged layout, two ragged dims": lambda: nested.nested_tensor(
            [torch.zeros(2, 3), torch.zeros(4, 5)], layout=torch.jagged
        ),
        "components of different dim": lambda: nested.nested_tensor(
            [torch.zeros(2, 3), torch.zeros(1, 2, 3)], layout=torch.jagged
        ),
    }.items():
        try:
            call()
            out[name] = "ok"
        except RuntimeError as err:
            out[name] = "RuntimeError: " + str(err).split(".")[0]
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(nested_construction())
