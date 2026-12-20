"""Why packing matters: the final state of a padded batch

From torch-tour core/22, Recurrent layers, embeddings and sequences. Runs on its own; needs torch.

Generated from src/torch_tour/core/t22_recurrent.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn.utils import rnn as rnn_utils


def _make(kind: str, input_size: int, hidden_size: int, **kwargs: Any) -> nn.RNNBase:
    """Build one of the three recurrent layers by name. All derive from RNNBase."""
    layers = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}
    return layers[kind](input_size, hidden_size, **kwargs)


def why_packing_matters(kind: str = "GRU", hidden_size: int = 4, seed: int = 0) -> dict[str, Any]:
    """Compare the final state from a padded batch, a packed batch and single sequences.

    Without packing, the layer keeps stepping through the padding of the short
    sequences, so their "final" state has been updated by zeros several times.
    Packing stops each sequence at its own last element.
    """
    torch.manual_seed(seed)
    layer = _make(kind, 2, hidden_size, batch_first=True)
    seqs = [torch.randn(n, 2) for n in (6, 3, 1)]
    lengths = torch.tensor([6, 3, 1])
    padded = rnn_utils.pad_sequence(seqs, batch_first=True)
    last = lambda state: (state[0] if kind == "LSTM" else state)[-1]  # noqa: E731
    with torch.no_grad():
        # Ground truth: every sequence run on its own.
        alone = torch.cat([last(layer(s.unsqueeze(0))[1]) for s in seqs])
        out_padded, state_padded = layer(padded)
        packed = rnn_utils.pack_padded_sequence(padded, lengths, batch_first=True)
        out_packed, state_packed = layer(packed)
        out_unpacked, _ = rnn_utils.pad_packed_sequence(out_packed, batch_first=True)
    h_padded, h_packed = last(state_padded), last(state_packed)
    # Without packing the right state can still be gathered from `output` at
    # index length-1; it is only h_n that is wrong.
    index = (lengths - 1).view(-1, 1, 1).expand(-1, 1, hidden_size)
    gathered = out_padded.gather(1, index).squeeze(1)
    return {
        "error of h_n per sequence, padded input (lengths 6, 3, 1)": (
            (h_padded - alone).abs().amax(dim=1).tolist()
        ),
        "error of h_n per sequence, packed input": (h_packed - alone).abs().amax(dim=1).tolist(),
        "packed h_n == each sequence alone": bool(torch.allclose(h_packed, alone, atol=1e-6)),
        "padded h_n == each sequence alone": bool(torch.allclose(h_padded, alone, atol=1e-6)),
        "output type for a packed input": type(out_packed).__name__,
        # After unpacking, positions past each length are exactly zero.
        "unpacked output is zero past each length": bool(
            (out_unpacked[1, 3:] == 0).all() and (out_unpacked[2, 1:] == 0).all()
        ),
        "padded output is zero past each length": bool((out_padded[2, 1:] == 0).all()),
        "padded output gathered at length-1 == each sequence alone": bool(
            torch.allclose(gathered, alone, atol=1e-6)
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(why_packing_matters())
