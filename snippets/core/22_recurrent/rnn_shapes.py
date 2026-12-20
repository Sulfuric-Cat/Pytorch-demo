"""Shapes of inputs, outputs and states

From torch-tour core/22, Recurrent layers, embeddings and sequences. Runs on its own; needs torch.

Generated from src/torch_tour/core/t22_recurrent.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from typing import Any

import torch
from torch import nn


def _make(kind: str, input_size: int, hidden_size: int, **kwargs: Any) -> nn.RNNBase:
    """Build one of the three recurrent layers by name. All derive from RNNBase."""
    layers = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}
    return layers[kind](input_size, hidden_size, **kwargs)


def rnn_shapes(
    kind: str = "LSTM",
    num_layers: int = 2,
    bidirectional: bool = True,
    batch_first: bool = True,
    proj_size: int = 0,
    batch: int = 3,
    steps: int = 5,
    input_size: int = 4,
    hidden_size: int = 6,
) -> dict[str, Any]:
    """Every tensor a recurrent layer takes and returns, for the chosen options.

    Two things to remember. `batch_first` changes the layout of the input and of
    `output`, but never of the states `h_n` / `c_n`, which are always
    (layers x directions, batch, hidden). And `output` holds the top layer at
    every time step, while `h_n` holds every layer at its last step.
    """
    if proj_size and kind != "LSTM":
        proj_size = 0  # only LSTM supports projections
    proj_size = min(proj_size, hidden_size - 1)
    kwargs: dict[str, Any] = {"proj_size": proj_size} if kind == "LSTM" else {}
    layer = _make(
        kind,
        input_size,
        hidden_size,
        num_layers=num_layers,
        bidirectional=bidirectional,
        batch_first=batch_first,
        **kwargs,
    )
    torch.manual_seed(0)
    x = (
        torch.randn(batch, steps, input_size)
        if batch_first
        else torch.randn(steps, batch, input_size)
    )
    with warnings.catch_warnings():
        # LSTM with projections prints a one-off note that oneDNN is not used.
        warnings.simplefilter("ignore")
        output, state = layer(x)
    h_n, c_n = state if kind == "LSTM" else (state, None)
    directions = 2 if bidirectional else 1
    out_size = proj_size or hidden_size

    # Put time on axis 1 so the comparisons below read the same either way.
    by_batch = output if batch_first else output.transpose(0, 1)
    facts: dict[str, Any] = {
        "input": tuple(x.shape),
        "input layout": "(batch, time, features)" if batch_first else "(time, batch, features)",
        "output": tuple(output.shape),
        "output layout": (
            f"({'batch, time' if batch_first else 'time, batch'}, directions * {out_size})"
        ),
        "h_n": tuple(h_n.shape),
        "h_n layout": "(layers * directions, batch, hidden): never batch-first",
        "c_n": tuple(c_n.shape) if c_n is not None else "only LSTM has a cell state",
        "isinstance(layer, nn.RNNBase)": isinstance(layer, nn.RNNBase),
        "parameters": sum(p.numel() for p in layer.parameters()),
        # The forward direction finishes at the last time step...
        "h_n[-directions] == output[:, -1, :H] (forward, top layer)": bool(
            torch.allclose(h_n[-directions], by_batch[:, -1, :out_size], atol=1e-6)
        ),
    }
    if bidirectional:
        # ...but the backward direction finishes at time step 0. Taking
        # output[:, -1] as "the summary" gives a backward half that has seen
        # one token only.
        facts["h_n[-1] == output[:, 0, H:] (backward, top layer)"] = bool(
            torch.allclose(h_n[-1], by_batch[:, 0, out_size:], atol=1e-6)
        )
        facts["h_n[-1] == output[:, -1, H:] (the common mistake)"] = bool(
            torch.allclose(h_n[-1], by_batch[:, -1, out_size:], atol=1e-6)
        )
    names = {name: tuple(p.shape) for name, p in layer.named_parameters()}
    return {"facts": facts, "parameters": names}


if __name__ == "__main__":
    from pprint import pprint

    pprint(rnn_shapes())
