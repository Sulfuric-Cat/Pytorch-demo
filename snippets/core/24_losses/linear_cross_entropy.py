"""LinearCrossEntropyLoss: the output layer and the loss in one, without the logits

From torch-tour core/24, Loss and distance functions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t24_losses.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


@contextlib.contextmanager
def single_thread() -> Iterator[None]:
    """Run tiny optimizations on one intra-op thread, then restore the setting."""
    saved = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(saved)


def linear_cross_entropy(
    batch: int = 256,
    in_features: int = 32,
    num_classes: int = 4096,
    batch_chunk_size: int = 32,
    seed: int = 0,
) -> dict[str, Any]:
    """Linear layer + cross entropy, optionally computed chunk by chunk.

    New in 2.13. The usual `CrossEntropyLoss(linear(h), target)` materializes
    a (batch, num_classes) logits tensor, plus its gradient in the backward
    pass. For a language-model head (num_classes = vocabulary of 100k+), that
    tensor is often the largest in the whole step. With `options=
    LinearCrossEntropyOptions(...)` the loss walks the batch in chunks and
    never holds all logits at once; with `options=None` it is the reference
    Linear + CrossEntropyLoss.
    """
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(batch, in_features, generator=g, requires_grad=True)
    target = torch.randint(0, num_classes, (batch,), generator=g)
    reference = nn.LinearCrossEntropyLoss(in_features, num_classes)
    options = nn.LinearCrossEntropyOptions(batch_chunk_size=batch_chunk_size)
    chunked = nn.LinearCrossEntropyLoss(in_features, num_classes, options=options)
    chunked.load_state_dict(reference.state_dict())
    weight = reference.linear.weight

    # The chunked kernels run many small matrix products; on a busy CPU the
    # thread pool made them seconds slower, one thread keeps them fast.
    with single_thread():
        loss_ref = reference(h, target)
        grad_h_ref, grad_w_ref = torch.autograd.grad(loss_ref, (h, weight))
        loss_chunked = chunked(h, target)
        grad_h, grad_w = torch.autograd.grad(loss_chunked, (h, chunked.linear.weight))
        classic = F.cross_entropy(h @ weight.T, target)

        # The default chunked backward consumes its saved gradients, so a second
        # backward through the same graph fails unless allow_retain_graph=True.
        second = chunked(h, target)
        second.backward(retain_graph=True)
        try:
            second.backward()
            second_backward = "allowed"
        except RuntimeError as err:
            second_backward = f"RuntimeError: {str(err).splitlines()[0][:90]}"
        h.grad = None

    def mib(elements: int) -> float:
        return round(elements * 4 / 2**20, 2)

    return {
        "parameters": {n: tuple(p.shape) for n, p in reference.named_parameters()},
        "loss (reference) == Linear + CrossEntropyLoss": bool(torch.isclose(loss_ref, classic)),
        "loss (chunked) == reference": bool(torch.isclose(loss_chunked, loss_ref, atol=1e-5)),
        "input gradients equal": bool(torch.allclose(grad_h, grad_h_ref, atol=1e-6)),
        "weight gradients equal": bool(torch.allclose(grad_w, grad_w_ref, atol=1e-6)),
        "F.linear_cross_entropy == module": bool(
            torch.isclose(F.linear_cross_entropy(h, weight, target), loss_ref)
        ),
        # float32 sizes of the tensors the reference path builds and the chunked one avoids.
        "full logits tensor, MiB": mib(batch * num_classes),
        "one chunk of logits, MiB": mib(min(batch_chunk_size, batch) * num_classes),
        "the input h itself, MiB": mib(batch * in_features),
        "second backward on the chunked path": second_backward,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(linear_cross_entropy())
