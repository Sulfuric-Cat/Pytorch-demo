"""Every classification model from its metadata

From torch-tour torchvision/04, Classification models and the weights API. Runs on its own; needs torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t04_models.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torchvision.models as models


def metadata_table() -> list[dict[str, Any]]:
    """Size, cost and accuracy of every classification model, without building one.

    The weights enums carry the numbers from the docs' tables, so the whole zoo
    can be compared in milliseconds. Models without pretrained weights would
    have no row; all classification builders have at least one checkpoint.
    """
    rows = []
    # module=models restricts the list to the classification builders; the
    # detection, segmentation and video ones live in sub-packages.
    for name in models.list_models(module=models):
        default = models.get_model_weights(name).DEFAULT
        metrics = next(iter(default.meta.get("_metrics", {}).values()), {})
        rows.append(
            {
                "model": name,
                "params (M)": round(default.meta["num_params"] / 1e6, 2),
                "GFLOPS": default.meta.get("_ops"),
                "acc@1": metrics.get("acc@1"),
                "file MB": default.meta.get("_file_size"),
                "crop size": default.transforms().crop_size[0],
            }
        )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(metadata_table())
