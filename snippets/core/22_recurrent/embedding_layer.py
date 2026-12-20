"""Embedding: a lookup table with gradients

From torch-tour core/22, Recurrent layers, embeddings and sequences. Runs on its own; needs torch.

Generated from src/torch_tour/core/t22_recurrent.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(embedding_layer())
