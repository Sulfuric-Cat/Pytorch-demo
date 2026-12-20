"""A cell unrolled by hand matches the layer

From torch-tour core/22, Recurrent layers, embeddings and sequences. Runs on its own; needs torch.

Generated from src/torch_tour/core/t22_recurrent.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def _make(kind: str, input_size: int, hidden_size: int, **kwargs: Any) -> nn.RNNBase:
    """Build one of the three recurrent layers by name. All derive from RNNBase."""
    layers = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}
    return layers[kind](input_size, hidden_size, **kwargs)


def cell_unrolled(
    kind: str = "GRU", steps: int = 6, hidden_size: int = 5, seed: int = 0
) -> dict[str, Any]:
    """Run RNNCell / LSTMCell / GRUCell in a Python loop and compare with the layer.

    The layer is the loop, moved into C++. Writing it out shows what the weight
    matrices are, why the gates are stacked in one matrix, and how to build
    variants the layers do not offer (per-step control, custom state updates).
    """
    torch.manual_seed(seed)
    input_size, batch = 3, 2
    layer = _make(kind, input_size, hidden_size, batch_first=True)
    cells = {"RNN": nn.RNNCell, "LSTM": nn.LSTMCell, "GRU": nn.GRUCell}
    cell = cells[kind](input_size, hidden_size)
    # Same weights: the layer's "_l0" parameters are the cell's parameters.
    cell.load_state_dict({name.removesuffix("_l0"): p for name, p in layer.state_dict().items()})

    x = torch.randn(batch, steps, input_size)
    h = torch.zeros(batch, hidden_size)
    c = torch.zeros(batch, hidden_size)
    by_cell, by_formula = [], []
    hf, cf = h.clone(), c.clone()
    w_ih, w_hh, b_ih, b_hh = cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh
    for t in range(steps):
        xt = x[:, t]
        if kind == "LSTM":
            h, c = cell(xt, (h, c))
            # Four gates stacked along dim 0 of the weights, in the order i, f, g, o.
            i, f, g, o = (xt @ w_ih.T + b_ih + hf @ w_hh.T + b_hh).chunk(4, dim=1)
            cf = torch.sigmoid(f) * cf + torch.sigmoid(i) * torch.tanh(g)
            hf = torch.sigmoid(o) * torch.tanh(cf)
        elif kind == "GRU":
            h = cell(xt, h)
            # Three blocks in the order r, z, n. The reset gate r multiplies the
            # hidden part of n AFTER its bias is added (a PyTorch/cuDNN detail).
            ir, iz, i_n = (xt @ w_ih.T + b_ih).chunk(3, dim=1)
            hr, hz, hn = (hf @ w_hh.T + b_hh).chunk(3, dim=1)
            r, z = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
            n = torch.tanh(i_n + r * hn)
            hf = (1 - z) * n + z * hf
        else:
            h = cell(xt, h)
            hf = torch.tanh(xt @ w_ih.T + b_ih + hf @ w_hh.T + b_hh)
        by_cell.append(h)
        by_formula.append(hf)

    output, _ = layer(x)
    # Only values are compared from here on; drop the autograd graphs.
    output = output.detach()
    stacked = torch.stack(by_cell, dim=1).detach()
    by_formula = [step.detach() for step in by_formula]
    return {
        "cell parameter shapes": {n: tuple(p.shape) for n, p in cell.named_parameters()},
        "gate blocks stacked in weight_ih": {"RNN": 1, "LSTM": 4, "GRU": 3}[kind],
        "cell loop == layer output": bool(torch.allclose(stacked, output, atol=1e-5)),
        "hand-written equations == layer output": bool(
            torch.allclose(torch.stack(by_formula, dim=1), output, atol=1e-5)
        ),
        "max difference (loop vs layer)": float((stacked - output).abs().max()),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(cell_unrolled())
