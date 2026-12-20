"""To and from padding: to_padded_tensor, narrow, masked_select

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


def padded_conversions(padding: float = -1.0, seed: int = 0) -> dict[str, Any]:
    """Convert between a padded dense batch and a nested tensor, both ways.

    `to_padded_tensor` always copies (the layouts differ in memory).
    `narrow` goes the other way without copying: it lays a jagged view over
    the padded tensor, which is non-contiguous until you call `.contiguous()`.
    """
    nested = torch.nested
    seqs = [torch.arange(1.0, 7.0).reshape(3, 2), torch.arange(7.0, 9.0).reshape(1, 2)]
    nt = nested.nested_tensor(seqs, layout=torch.jagged)
    padded = nested.to_padded_tensor(nt, padding)
    # output_size pads further. For the jagged layout only its ragged entry
    # is used in this build: the feature dim stays 2 although 3 was asked.
    bigger = nested.to_padded_tensor(nt, padding, output_size=(2, 4, 3))
    with _quiet():
        strided = nested.nested_tensor(seqs)
    bigger_strided = nested.to_padded_tensor(strided, padding, output_size=(2, 4, 3))
    # A too-small output_size raises for the strided layout but silently
    # truncates for the jagged layout in this build.
    truncated = nested.to_padded_tensor(nt, padding, output_size=(2, 2, 2))
    try:
        nested.to_padded_tensor(strided, padding, output_size=(2, 2, 2))
        strided_small = "ok"
    except RuntimeError as err:
        strided_small = "RuntimeError: " + str(err)

    g = torch.Generator().manual_seed(seed)
    batch = torch.randn(3, 5, 2, generator=g)
    lengths = torch.tensor([3, 2, 5])
    view = nested.narrow(batch, 1, 0, lengths, layout=torch.jagged)
    batch[0, 0, 0] = 100.0  # written after narrow: the view sees it
    packed = view.contiguous()

    # masked_select keeps the True elements of each row: a natural source of
    # ragged data (e.g. the tokens of each sentence that pass a filter).
    scores = torch.arange(12.0).reshape(3, 4)
    picked = nested.masked_select(scores, scores % 3 == 0)
    return {
        "to_padded_tensor(nt, padding)": padded,
        "jagged: output_size=(2, 4, 3) gives shape": tuple(bigger.shape),
        "strided: output_size=(2, 4, 3) gives shape": tuple(bigger_strided.shape),
        "jagged: output_size=(2, 2, 2) (too small)": truncated,
        "strided: output_size=(2, 2, 2) (too small)": strided_small,
        "narrow(batch (3, 5, 2), dim=1, lengths=[3, 2, 5]).shape": str(view.shape),
        "narrow result is contiguous": view.is_contiguous(),
        "view sees a later write to batch": float(view.unbind()[0][0, 0]),
        "after .contiguous(): values().shape": tuple(packed.values().shape),
        "masked_select(arange(12).reshape(3, 4), x % 3 == 0)": [
            t.tolist() for t in picked.unbind()
        ],
        "masked_select result layout": str(picked.layout),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(padded_conversions())
