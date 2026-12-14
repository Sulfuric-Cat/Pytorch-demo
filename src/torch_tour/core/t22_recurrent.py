"""core/22 · Recurrent layers, embeddings and sequences.

Recurrent layers read a sequence one step at a time and carry a state forward.
Their API is where most shape confusion in PyTorch lives: time-first by
default, two different "last state" tensors, and batches whose sequences have
different lengths. This topic lays out every shape, unrolls the layers by hand,
and shows what padding does to the result when it is not packed away.

Docs: https://docs.pytorch.org/docs/2.15/nn.html#recurrent-layers
      https://docs.pytorch.org/docs/2.15/nn.html#sparse-layers
      https://docs.pytorch.org/docs/2.15/generated/torch.nn.utils.rnn.PackedSequence.html
"""

from __future__ import annotations

import contextlib
import math
import warnings
from collections.abc import Iterator
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import rnn as rnn_utils

from torch_tour import training
from torch_tour.env import pick_device
from torch_tour.registry import Api, Topic, demo

TOPIC = Topic(
    id="core/22",
    title="Recurrent layers, embeddings and sequences",
    summary=(
        "Shapes of RNN, LSTM and GRU for every option, the layers unrolled by hand "
        "with their cells, padding and packing of variable-length batches, "
        "Embedding and EmbeddingBag, and a small sequence model trained live."
    ),
    apis=(
        Api("torch.nn.RNNBase"),
        Api("torch.nn.RNN"),
        Api("torch.nn.LSTM"),
        Api("torch.nn.GRU"),
        Api("torch.nn.RNNCell"),
        Api("torch.nn.LSTMCell"),
        Api("torch.nn.GRUCell"),
        Api("torch.nn.utils.rnn.PackedSequence"),
        Api("torch.nn.utils.rnn.pad_sequence"),
        Api("torch.nn.utils.rnn.pack_padded_sequence"),
        Api("torch.nn.utils.rnn.pad_packed_sequence"),
        Api("torch.nn.utils.rnn.pack_sequence"),
        Api("torch.nn.utils.rnn.unpad_sequence"),
        Api("torch.nn.utils.rnn.unpack_sequence"),
        Api("torch.nn.utils.rnn.invert_permutation"),
        Api("torch.nn.Embedding"),
        Api("torch.nn.EmbeddingBag"),
        Api("torch.nn.functional.embedding"),
        Api("torch.nn.functional.embedding_bag"),
        Api("torch.nn.functional.one_hot"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/nn.html#recurrent-layers",
        "https://docs.pytorch.org/docs/2.15/nn.html#sparse-layers",
        "https://docs.pytorch.org/docs/2.15/nn.html#utilities",
        "https://docs.pytorch.org/docs/2.15/nn.functional.html#sparse-functions",
    ),
)


def _make(kind: str, input_size: int, hidden_size: int, **kwargs: Any) -> nn.RNNBase:
    """Build one of the three recurrent layers by name. All derive from RNNBase."""
    layers = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}
    return layers[kind](input_size, hidden_size, **kwargs)


@demo("Shapes of inputs, outputs and states")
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


@demo("A cell unrolled by hand matches the layer")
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


@demo("Hidden-state trajectories over time")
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


@demo("pad_sequence, pack_padded_sequence and PackedSequence")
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


@demo("Why packing matters: the final state of a padded batch")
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


@demo("Embedding: a lookup table with gradients")
def embedding_layer(
    padding_idx: int = 0, max_norm: float = 0.0, sparse: bool = False, seed: int = 0
) -> dict[str, Any]:
    """Indices in, rows of a weight matrix out.

    An embedding is a Linear layer applied to one-hot vectors, implemented as
    indexing so that the one-hot vectors are never built. Only the rows that
    were looked up receive a gradient.
    """
    torch.manual_seed(seed)
    vocab, dim = 6, 3
    emb = nn.Embedding(
        vocab, dim, padding_idx=padding_idx, max_norm=max_norm or None, sparse=sparse
    )
    before = emb.weight.detach().clone()
    tokens = torch.tensor([[1, 2, 2, padding_idx], [4, padding_idx, padding_idx, padding_idx]])
    out = emb(tokens)
    out.sum().backward()
    grad = emb.weight.grad
    dense_grad = grad.to_dense() if grad.is_sparse else grad
    facts: dict[str, Any] = {
        "weight shape (num_embeddings, embedding_dim)": tuple(emb.weight.shape),
        "input shape -> output shape": (tuple(tokens.shape), tuple(out.shape)),
        "output == weight[tokens]": bool(torch.equal(out, emb.weight[tokens])),
        "F.embedding == layer": bool(
            torch.equal(F.embedding(tokens, emb.weight, padding_idx=padding_idx), out)
        ),
        # One-hot times the weight matrix is the same lookup, done the slow way.
        "one_hot(tokens) @ weight == output": bool(
            torch.allclose(F.one_hot(tokens, vocab).float() @ emb.weight, out)
        ),
        # The padding row starts at zero and never gets a gradient, so it stays zero.
        "padding row is zero": bool((emb.weight[padding_idx] == 0).all()),
        "gradient of the padding row is zero": bool((dense_grad[padding_idx] == 0).all()),
        # Token 2 was looked up twice: its gradient is accumulated twice.
        "gradient row sums (per token id)": dense_grad.sum(dim=1).tolist(),
        "rows that received a gradient": dense_grad.abs().sum(dim=1).nonzero().flatten().tolist(),
        # sparse=True returns a sparse gradient holding only the touched rows:
        # a large saving for big vocabularies, but only some optimizers accept
        # it (SGD, SparseAdam, Adagrad).
        "weight.grad layout": str(grad.layout),
    }
    if max_norm:
        # max_norm is enforced at lookup time, IN PLACE on the weight, and only
        # for the rows that were looked up.
        after = emb.weight.detach()
        facts["row norms before (looked-up rows 1, 2, 4)"] = before.norm(dim=1)[[1, 2, 4]].tolist()
        facts["row norms after"] = after.norm(dim=1)[[1, 2, 4]].tolist()
        facts["rows never looked up keep their norm"] = bool(torch.equal(after[3], before[3]))

    pretrained = torch.arange(12.0).view(4, 3)
    frozen = nn.Embedding.from_pretrained(pretrained)
    tuned = nn.Embedding.from_pretrained(pretrained, freeze=False)
    facts["from_pretrained: requires_grad (default freeze=True)"] = frozen.weight.requires_grad
    facts["from_pretrained(freeze=False): requires_grad"] = tuned.weight.requires_grad
    facts["one_hot infers num_classes from the largest index"] = tuple(F.one_hot(tokens).shape)
    return {"weight": emb.weight.detach().clone(), "tokens": tokens, "facts": facts}


@demo("EmbeddingBag: look up and reduce in one step")
def embedding_bag(mode: str = "mean", seed: int = 0) -> dict[str, Any]:
    """Pool the embeddings of variable-length bags without padding.

    The input is one flat list of indices plus `offsets` that say where each
    bag starts. It computes the same as Embedding followed by sum / mean / max,
    without materializing the per-token embeddings: the classic layer for
    bag-of-words text models and for the sparse features of recommenders.
    """
    torch.manual_seed(seed)
    bag = nn.EmbeddingBag(10, 3, mode=mode)
    flat = torch.tensor([1, 2, 4, 5, 4, 3, 2, 9])
    offsets = torch.tensor([0, 4, 5])  # bags: [1,2,4,5], [4], [3,2,9]
    out = bag(flat, offsets)

    table = nn.Embedding.from_pretrained(bag.weight.detach())
    pieces = [table(flat[0:4]), table(flat[4:5]), table(flat[5:8])]
    reduce = {
        "sum": lambda t: t.sum(dim=0),
        "mean": lambda t: t.mean(dim=0),
        "max": lambda t: t.amax(dim=0),
    }[mode]
    by_hand = torch.stack([reduce(p) for p in pieces])

    facts: dict[str, Any] = {
        "bags": [flat[0:4].tolist(), flat[4:5].tolist(), flat[5:8].tolist()],
        "output shape (bags, embedding_dim)": tuple(out.shape),
        f"== Embedding followed by {mode}": bool(torch.allclose(out, by_hand, atol=1e-6)),
        "F.embedding_bag == layer": bool(
            torch.equal(F.embedding_bag(flat, bag.weight, offsets, mode=mode), out)
        ),
        # A 2-D input is a batch of equal-length bags and needs no offsets.
        "2-D input (2 bags of 3)": tuple(bag(torch.tensor([[1, 2, 3], [4, 5, 6]])).shape),
    }
    if mode == "sum":
        # per_sample_weights turns the sum into a weighted sum (e.g. TF-IDF
        # weights). It is only implemented for mode='sum'.
        weights = torch.tensor([1.0, 0.0, 0.0, 0.0, 2.0, 0.5, 0.5, 0.0])
        weighted = bag(flat, offsets, per_sample_weights=weights)
        expected = torch.stack(
            [(p * w[:, None]).sum(0) for p, w in zip(pieces, weights.split([4, 1, 3]), strict=True)]
        )
        facts["per_sample_weights == weighted sum"] = bool(
            torch.allclose(weighted, expected, atol=1e-6)
        )
    else:
        try:
            bag(flat, offsets, per_sample_weights=torch.ones(8))
        except (NotImplementedError, RuntimeError, ValueError) as err:
            facts[f"per_sample_weights with mode='{mode}'"] = type(err).__name__
    # include_last_offset: offsets has one extra entry, the end of the last bag
    # (the CSR convention), which makes empty trailing bags expressible.
    csr = nn.EmbeddingBag.from_pretrained(bag.weight.detach(), mode=mode, include_last_offset=True)
    facts["include_last_offset: offsets [0, 4, 5, 8] gives"] = tuple(
        csr(flat, torch.tensor([0, 4, 5, 8])).shape
    )
    # padding_idx entries are skipped by the reduction (and not counted by mean).
    skip = nn.EmbeddingBag.from_pretrained(bag.weight.detach(), mode=mode, padding_idx=9)
    without_nine = torch.stack([reduce(pieces[0]), reduce(pieces[1]), reduce(table(flat[5:7]))])
    facts["padding_idx=9: index 9 is ignored"] = bool(
        torch.allclose(skip(flat, offsets), without_nine, atol=1e-6)
    )
    return {"output": out, "facts": facts}


@contextlib.contextmanager
def single_thread() -> Iterator[None]:
    """Run the enclosed code on one intra-op thread, then restore the setting.

    The tensors in this topic's training demo are tiny. Splitting such work
    over a thread pool costs more than it saves, and on a machine whose cores
    are busy the pool's waiting threads can make a step tens of times slower.
    """
    saved = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        # Process-wide setting: put it back even if training is interrupted.
        torch.set_num_threads(saved)


class Forecaster(nn.Module):
    """A recurrent layer plus a linear read-out applied at every time step."""

    def __init__(self, kind: str, hidden_size: int) -> None:
        super().__init__()
        self.rnn = _make(kind, 1, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.rnn(x)
        return self.head(output)


def noisy_sines(
    n: int, steps: int, noise: float, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sine waves with random frequency and phase; the target is the next clean value."""
    t = torch.arange(steps + 1, dtype=torch.float32)
    freq = 0.15 + 0.35 * torch.rand(n, 1, generator=generator)
    phase = 2 * math.pi * torch.rand(n, 1, generator=generator)
    clean = torch.sin(freq * t + phase)
    noisy = clean + noise * torch.randn(n, steps + 1, generator=generator)
    return noisy[:, :-1, None], clean[:, 1:, None]


@demo(
    "Train a tiny sequence model: predict the next value of a noisy sine",
    slow=True,
    fast={"steps": 30, "hidden_size": 16},
)
def train_forecaster(
    kind: str = "GRU",
    hidden_size: int = 32,
    steps: int = 300,
    lr: float = 0.01,
    noise: float = 0.1,
    seed: int = 0,
    device: str = "auto",
    writer: Any = None,
    result: dict[str, Any] | None = None,
) -> Iterator[training.Step]:
    """Fit a one-layer recurrent model with `training.fit`, one record per step.

    Each sequence has its own frequency, so the model cannot memorize one curve:
    it has to infer the frequency from the steps seen so far, which is why its
    error falls along the sequence. Pass a dict as `result` to receive the test
    predictions and two baselines when training ends.
    """
    g = torch.Generator().manual_seed(seed)
    # The model's initial weights come from the global RNG.
    torch.manual_seed(seed)
    target_device = pick_device(device)
    x, y = noisy_sines(256, 40, noise, g)
    x_test, y_test = noisy_sines(64, 40, noise, g)
    model = Forecaster(kind, hidden_size).to(target_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    with single_thread():
        yield from training.fit(
            model,
            nn.MSELoss(),
            optimizer,
            training.full_batch(x, y),
            steps=steps,
            writer=writer,
            device=target_device,
            # Recurrent models are the textbook case for exploding gradients;
            # clipping the global norm is the standard safeguard.
            clip_grad_norm=1.0,
        )
        if result is not None:
            model.eval()
            with torch.no_grad():
                prediction = model(x_test.to(target_device)).cpu()
            error = (prediction - y_test) ** 2
            result.update(
                {
                    "input": x_test[0, :, 0],
                    "target": y_test[0, :, 0],
                    "prediction": prediction[0, :, 0],
                    "test mse": float(error.mean()),
                    # Baseline 1: repeat the last (noisy) observation.
                    "mse of 'repeat the last value'": float(((x_test - y_test) ** 2).mean()),
                    # Baseline 2: always predict the mean of the targets (zero).
                    "mse of 'predict zero'": float((y_test**2).mean()),
                    # The model needs a few steps to lock on to the frequency.
                    "mse on steps 0-4": float(error[:, :5].mean()),
                    "mse on steps 20-39": float(error[:, 20:].mean()),
                }
            )
