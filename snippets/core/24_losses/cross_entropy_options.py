"""CrossEntropyLoss: options, soft targets and its gradient

From torch-tour core/24, Loss and distance functions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t24_losses.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def cross_entropy_options(label_smoothing: float = 0.1, seed: int = 0) -> dict[str, Any]:
    """Cross entropy takes raw logits and combines LogSoftmax with NLLLoss.

    Passing probabilities (after a softmax) instead of logits is a silent bug:
    the loss still trains, but on squashed inputs. Targets can be class
    indices or full probability distributions (soft labels, mixup), and the
    class axis is always dim 1, also for per-pixel or per-token losses.
    """
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(6, 4, generator=g, requires_grad=True)
    labels = torch.randint(0, 4, (6,), generator=g)
    ce = nn.CrossEntropyLoss()(logits, labels)
    via_nll = nn.NLLLoss()(nn.LogSoftmax(dim=1)(logits), labels)
    by_hand = -logits.log_softmax(1)[torch.arange(6), labels].mean()
    (grad,) = torch.autograd.grad(ce, logits)
    one_hot = F.one_hot(labels, 4).float()
    smooth = nn.CrossEntropyLoss(label_smoothing=label_smoothing)(logits, labels)
    # Label smoothing == cross entropy against (1-e) * one-hot + e / C.
    soft_equivalent = F.cross_entropy(logits, (1 - label_smoothing) * one_hot + label_smoothing / 4)
    soft_targets = torch.randn(6, 4, generator=g).softmax(1)
    seg_logits = torch.randn(2, 4, 3, 3, generator=g)  # (batch, classes, H, W)
    seg_labels = torch.randint(0, 4, (2, 3, 3), generator=g)
    return {
        "CrossEntropyLoss == NLLLoss(LogSoftmax(x))": bool(torch.isclose(ce, via_nll)),
        "== mean of -log softmax at the target": bool(torch.isclose(ce, by_hand)),
        # The gradient is (softmax - one-hot) / batch: errors pushed back as probabilities.
        "d loss / d logits == (softmax - one_hot) / N": bool(
            torch.allclose(grad, (logits.softmax(1) - one_hot) / 6, atol=1e-6)
        ),
        f"label_smoothing={label_smoothing}": round(float(smooth.detach()), 4),
        "== CE against smoothed probability targets": bool(
            torch.isclose(smooth, soft_equivalent, atol=1e-6)
        ),
        "probability targets accepted (soft labels)": round(
            float(F.cross_entropy(logits.detach(), soft_targets)), 4
        ),
        "per-pixel CE: logits (N, C, H, W), target (N, H, W) -> loss shape": tuple(
            F.cross_entropy(seg_logits, seg_labels, reduction="none").shape
        ),
        "mistake: softmax first, then CE": round(
            float(F.cross_entropy(logits.softmax(1), labels).detach()), 4
        ),
        "correct CE on logits": round(float(ce.detach()), 4),
        # CE applies its own softmax. The most confident softmaxed input,
        # [1, 0, 0, 0], becomes probabilities e/(e+3), so the loss can never get
        # below log(e + 3) - 1, and its gradients stay small: training stalls.
        "lowest CE reachable from softmaxed inputs (4 classes)": round(
            float(F.cross_entropy(torch.tensor([[1.0, 0, 0, 0]]), torch.tensor([0]))), 4
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(cross_entropy_options())
