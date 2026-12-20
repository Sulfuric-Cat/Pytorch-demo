"""Edit distance and word error rate

From torch-tour torchaudio/05, Multi-channel processing and metrics. Runs on its own; needs torchaudio.

Generated from src/torch_tour/ecosystem/torchaudio/t05_multichannel.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torchaudio.functional as F


def edit_distances(
    reference: str = "the cat sat on the mat", hypothesis: str = "the cat sit on mat"
) -> dict[str, Any]:
    """edit_distance counts insertions, deletions and substitutions (Levenshtein).

    It works on any sequences: strings give character edits, lists of words
    give word edits. Word error rate is the word edit distance divided by
    the number of reference words, which is why it can exceed 100 %.
    """
    ref_words, hyp_words = reference.split(), hypothesis.split()
    words = F.edit_distance(ref_words, hyp_words)
    chars = F.edit_distance(reference, hypothesis)
    return {
        "word edits": words,
        "character edits": chars,
        "WER": round(words / max(len(ref_words), 1), 3),
        "CER": round(chars / max(len(reference), 1), 3),
        "edit_distance('kitten', 'sitting')": F.edit_distance("kitten", "sitting"),
        "edit_distance([1, 2, 3], [1, 3])": F.edit_distance([1, 2, 3], [1, 3]),
        # Every extra word is an insertion, so WER has no upper bound.
        "WER for reference 'yes', hypothesis 'no no no'": F.edit_distance(
            ["yes"], ["no", "no", "no"]
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(edit_distances())
