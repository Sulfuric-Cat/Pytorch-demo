"""CTC forced alignment

From torch-tour torchaudio/04, Models, losses and alignment. Runs on its own; needs torch, torchaudio.

Generated from src/torch_tour/ecosystem/torchaudio/t04_models.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchaudio.functional as F


def synthetic_emission(
    transcript: str = "HELLO", frames: int = 60, noise: float = 1.0, seed: int = 0
) -> tuple[torch.Tensor, list[str], list[tuple[str, int, int]]]:
    """A CTC log-probability matrix with a known alignment.

    Each character is given a span of frames (with blanks between), its log
    probability is raised there, and noise is added. Returns the emission
    (1, frames, tokens), the token list (blank first) and the true spans.
    """
    g = torch.Generator().manual_seed(seed)
    labels = ["-", *sorted(set(transcript))]
    logits = noise * torch.randn(frames, len(labels), generator=g)
    logits[:, 0] += 2.0  # blanks dominate where nothing is said
    edges = torch.linspace(4, frames - 4, len(transcript) + 1).round().long().tolist()
    truth = []
    for i, ch in enumerate(transcript):
        start, end = edges[i] + 1, edges[i + 1] - 1
        logits[start:end, labels.index(ch)] += 5.0
        truth.append((ch, start, end))
    return logits.log_softmax(-1).unsqueeze(0), labels, truth


def forced_alignment(
    transcript: str = "HELLO", noise: float = 1.0, seed: int = 0
) -> dict[str, Any]:
    """Given the emission and the known transcript, find which frames say what.

    forced_align runs the Viterbi algorithm over the CTC graph of the
    transcript: the most likely path that spells exactly these tokens. It
    returns one label per frame (blank or a token) with its log probability.
    merge_tokens turns repeated labels into TokenSpans (token, start, end,
    score), with end exclusive. Repeated letters (LL) need a blank in between,
    which is why CTC cannot merge them by accident.
    """
    emission, labels, truth = synthetic_emission(transcript, noise=noise, seed=seed)
    targets = torch.tensor([[labels.index(ch) for ch in transcript]], dtype=torch.int32)
    aligned, scores = F.forced_align(emission, targets, blank=0)
    # Scores are log probabilities; exp() makes the span score a mean probability.
    spans = F.merge_tokens(aligned[0], scores[0].exp(), blank=0)
    rows = [
        {
            "label": labels[span.token],
            "token": span.token,
            "start": span.start,
            "end": span.end,
            "true start": truth[i][1],
            "true end": truth[i][2],
            "mean probability": round(float(span.score), 3),
            "is a TokenSpan": isinstance(span, F.TokenSpan),
        }
        for i, span in enumerate(spans)
    ]
    return {
        "emission": emission[0],
        "labels": labels,
        "spans": [{"label": r["label"], "start": r["start"], "end": r["end"]} for r in rows],
        "rows": rows,
        "frame labels": "".join(labels[i] for i in aligned[0].tolist()),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(forced_alignment())
