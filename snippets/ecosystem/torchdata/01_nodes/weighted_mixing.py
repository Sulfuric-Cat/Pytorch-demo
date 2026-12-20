"""Mixing sources with MultiNodeWeightedSampler

From torch-tour torchdata/01, torchdata.nodes. Runs on its own; needs torchdata.

Generated from src/torch_tour/ecosystem/torchdata/t01_nodes.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import torchdata.nodes as tn


def weighted_mixing(
    weight_a: float = 0.5,
    weight_b: float = 0.2,
    weight_c: float = 0.3,
    stop: str = "CYCLE_UNTIL_ALL_DATASETS_EXHAUSTED",
    seed: int = 0,
) -> dict[str, Any]:
    """Draw each item from a source chosen at random by weight; stop_criteria decides when to end.

    The sources have 100, 20 and 50 items. CYCLE_UNTIL_ALL_DATASETS_EXHAUSTED
    restarts a source that runs out until every source has been exhausted at
    least once; ALL_DATASETS_EXHAUSTED never restarts and keeps drawing from
    the sources that remain; FIRST_DATASET_EXHAUSTED stops at the first
    exhausted source; CYCLE_FOREVER never stops (only the first 300 items are
    taken here).
    """
    sizes = {"a": 100, "b": 20, "c": 50}
    offsets = {"a": 0, "b": 1000, "c": 2000}
    sources = {k: tn.IterableWrapper(range(offsets[k], offsets[k] + n)) for k, n in sizes.items()}
    weights = {"a": weight_a, "b": weight_b, "c": weight_c}
    sampler = tn.MultiNodeWeightedSampler(
        sources, weights, stop_criteria=getattr(tn.StopCriteria, stop), seed=seed
    )
    # CYCLE_FOREVER never raises StopIteration, so the loop must cap the count.
    items = []
    for item in tn.Loader(sampler):
        items.append(item)
        if len(items) >= 300:
            break

    def source_of(item: int) -> str:
        return "a" if item < 1000 else "b" if item < 2000 else "c"

    counts = Counter(source_of(i) for i in items)
    total_weight = sum(weights.values())
    return {
        "stop criteria": stop,
        "items drawn": len(items),
        "items per source": {k: counts.get(k, 0) for k in sizes},
        "source sizes": sizes,
        "observed share": {k: counts.get(k, 0) / max(len(items), 1) for k in sizes},
        "weight share": {k: w / total_weight for k, w in weights.items()},
        "first 20 sources": "".join(source_of(i) for i in items[:20]),
        "StopCriteria values": [c for c in dir(tn.StopCriteria) if c.isupper()],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(weighted_mixing())
