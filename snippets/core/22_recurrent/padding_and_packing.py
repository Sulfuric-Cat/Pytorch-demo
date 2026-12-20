"""pad_sequence, pack_padded_sequence and PackedSequence

From torch-tour core/22, Recurrent layers, embeddings and sequences. Runs on its own; needs torch.

Generated from src/torch_tour/core/t22_recurrent.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.nn.utils import rnn as rnn_utils


def padding_and_packing(
    lengths: tuple[int, ...] = (2, 5, 3), padding_value: float = 0.0
) -> dict[str, Any]:
    """Batch sequences of different lengths, and what the packed form stores.

    A `PackedSequence` holds only the real elements, ordered time step by time
    step (all first elements, then all second elements, ...), plus
    `batch_sizes`: how many sequences are still running at each step. A
    recurrent layer given one processes exactly those elements and no padding.
    """
    # Values encode (sequence, step) as 10*sequence + step, so they can be followed.
    seqs = [torch.arange(n, dtype=torch.float32) + 10 * i for i, n in enumerate(lengths)]
    padded = rnn_utils.pad_sequence(seqs, batch_first=True, padding_value=padding_value)
    left = rnn_utils.pad_sequence(seqs, batch_first=True, padding_side="left")
    lens = torch.tensor(lengths)

    # enforce_sorted=False sorts by length internally and remembers the
    # permutation; with the default (True) unsorted input is an error.
    packed = rnn_utils.pack_padded_sequence(padded, lens, batch_first=True, enforce_sorted=False)
    try:
        rnn_utils.pack_padded_sequence(padded, lens, batch_first=True)
        sorted_error = "no error: the lengths were already sorted"
    except RuntimeError as err:
        sorted_error = str(err).split(".")[0]

    unpacked, out_lens = rnn_utils.pad_packed_sequence(packed, batch_first=True)
    longer, _ = rnn_utils.pad_packed_sequence(
        packed, batch_first=True, total_length=max(lengths) + 2
    )
    direct = rnn_utils.pack_sequence(seqs, enforce_sorted=False)
    return {
        "padded": padded,
        "lengths": list(lengths),
        "padded with padding_side='left'": left,
        "type": type(packed).__name__,
        "is a PackedSequence": isinstance(packed, rnn_utils.PackedSequence),
        "data": packed.data,
        "batch_sizes": packed.batch_sizes.tolist(),
        # Longest sequence first: the order in which rows were packed.
        "sorted_indices": packed.sorted_indices.tolist(),
        "unsorted_indices": packed.unsorted_indices.tolist(),
        "invert_permutation(sorted_indices) == unsorted_indices": bool(
            torch.equal(
                rnn_utils.invert_permutation(packed.sorted_indices), packed.unsorted_indices
            )
        ),
        "sum(batch_sizes) == number of real elements": int(packed.batch_sizes.sum())
        == sum(lengths),
        "enforce_sorted=True on this input": sorted_error,
        # Unpacking pads with zeros again (its own padding_value argument).
        "pad_packed_sequence restores the zero-padded batch": bool(
            torch.equal(unpacked, rnn_utils.pad_sequence(seqs, batch_first=True))
        ),
        "lengths returned by pad_packed_sequence": out_lens.tolist(),
        # total_length pads further: needed under DataParallel, where every
        # replica must return the same time dimension.
        "with total_length=max+2": tuple(longer.shape),
        "pack_sequence(list) == pack_padded_sequence(pad_sequence(list))": bool(
            torch.equal(direct.data, packed.data)
        ),
        "unpad_sequence lengths": [
            len(s) for s in rnn_utils.unpad_sequence(padded, lens, batch_first=True)
        ],
        "unpack_sequence returns the original list": all(
            torch.equal(a, b) for a, b in zip(rnn_utils.unpack_sequence(direct), seqs, strict=True)
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(padding_and_packing())
