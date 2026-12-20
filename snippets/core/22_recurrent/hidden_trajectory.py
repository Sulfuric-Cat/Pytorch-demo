"""Hidden-state trajectories over time

From torch-tour core/22, Recurrent layers, embeddings and sequences. Runs on its own; needs torch.

Generated from src/torch_tour/core/t22_recurrent.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn


def _make(kind: str, input_size: int, hidden_size: int, **kwargs: Any) -> nn.RNNBase:
    """Build one of the three recurrent layers by name. All derive from RNNBase."""
    layers = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}
    return layers[kind](input_size, hidden_size, **kwargs)


def hidden_trajectory(
    kind: str = "GRU", hidden_size: int = 12, steps: int = 40, seed: int = 0
) -> dict[str, Any]:
    """Feed a pulse and a sine into an untrained layer and record every state.

    Even at random initialization the picture shows what the layer is: a
    dynamical system driven by the input. Some units follow the input, others
    integrate it and decay slowly. For an LSTM the cell state is shown too; it
    is unbounded, unlike the hidden state, which a tanh keeps inside (-1, 1).
    """
    torch.manual_seed(seed)
    layer = _make(kind, 1, hidden_size, batch_first=True)
    t = torch.arange(steps, dtype=torch.float32)
    # A short pulse followed by silence, then a sine: memory and tracking in one run.
    signal = torch.where((t >= 3) & (t < 6), 1.0, 0.0) + torch.where(
        t >= steps // 2, torch.sin(2 * math.pi * (t - steps // 2) / 8), 0.0
    )
    x = signal.view(1, steps, 1)
    with torch.no_grad():
        output, state = layer(x)
    result = {
        "input": signal,
        # (hidden unit, time): one row per unit so time reads left to right.
        "hidden state": output[0].T,
        "hidden range": (float(output.min()), float(output.max())),
    }
    if kind == "LSTM":
        cell = nn.LSTMCell(1, hidden_size)
        cell.load_state_dict({n.removesuffix("_l0"): p for n, p in layer.state_dict().items()})
        h = c = torch.zeros(1, hidden_size)
        cells = []
        with torch.no_grad():
            # The layer returns only the final cell state, so the trajectory
            # has to be collected step by step with the cell.
            for step in range(steps):
                h, c = cell(x[:, step], (h, c))
                cells.append(c[0])
        result["cell state"] = torch.stack(cells, dim=1)
        result["final cell state matches the layer"] = bool(
            torch.allclose(cells[-1], state[1][0, 0], atol=1e-5)
        )
    return result


if __name__ == "__main__":
    from pprint import pprint

    pprint(hidden_trajectory())
