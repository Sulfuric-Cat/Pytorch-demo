"""CTC: summing over every alignment by brute force

From torch-tour core/24, Loss and distance functions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t24_losses.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def ctc_example(frames: int = 5, target: str = "ab", seed: int = 0) -> dict[str, Any]:
    """CTCLoss is -log of the total probability of all frame-level paths
    that collapse to the target.

    A path assigns one symbol (or the blank "_") to each frame; collapsing
    merges repeats and then drops blanks ("aa_b" -> "ab"). With an alphabet of
    3 and a handful of frames every path can be listed, so the loss can be
    checked by brute force.
    """
    alphabet = "_ab"  # index 0 is the blank, as CTCLoss expects by default
    g = torch.Generator().manual_seed(seed)
    log_probs = torch.randn(frames, 1, len(alphabet), generator=g).log_softmax(2)
    labels = torch.tensor([[alphabet.index(c) for c in target]])
    loss_sum = nn.CTCLoss(reduction="sum")(
        log_probs, labels, torch.tensor([frames]), torch.tensor([len(target)])
    )

    def collapse(path: tuple[int, ...]) -> str:
        merged = [s for i, s in enumerate(path) if i == 0 or s != path[i - 1]]
        return "".join(alphabet[s] for s in merged if s != 0)

    probs = log_probs[:, 0].exp()
    matching = []
    total = 0.0
    for path in itertools.product(range(len(alphabet)), repeat=frames):
        p = float(torch.prod(probs[torch.arange(frames), torch.tensor(path)]))
        if collapse(path) == target:
            total += p
            matching.append({"path": "".join(alphabet[s] for s in path), "probability": p})
    matching.sort(key=lambda r: -r["probability"])
    greedy = tuple(int(i) for i in probs.argmax(1))
    # A target that needs more frames than exist has probability 0: loss inf.
    too_long = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1]])
    lengths = (torch.tensor([frames]), torch.tensor([8]))
    infinite = F.ctc_loss(log_probs, too_long, *lengths, reduction="sum")
    zeroed = F.ctc_loss(log_probs, too_long, *lengths, reduction="sum", zero_infinity=True)
    return {
        "per-frame probabilities (frame x [_, a, b])": probs,
        "paths": matching[:12],
        "facts": {
            "paths in total": len(alphabet) ** frames,
            "paths that collapse to the target": len(matching),
            # No path at all (target too long for the frames) means probability 0.
            "-log(sum of their probabilities)": round(-math.log(total), 5)
            if total > 0
            else math.inf,
            "CTCLoss(reduction='sum')": round(float(loss_sum), 5),
            # The default 'mean' divides each loss by its target length first.
            "CTCLoss(reduction='mean')": round(
                float(
                    F.ctc_loss(
                        log_probs, labels, torch.tensor([frames]), torch.tensor([len(target)])
                    )
                ),
                5,
            ),
            "sum / target length": round(float(loss_sum) / len(target), 5),
            "greedy decoding (argmax per frame, collapsed)": collapse(greedy),
            "target of 8 repeated a's in 5 frames": float(infinite),
            "... with zero_infinity=True": float(zeroed),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(ctc_example())
