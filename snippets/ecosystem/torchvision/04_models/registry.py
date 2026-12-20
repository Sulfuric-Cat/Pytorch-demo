"""The model registry

From torch-tour torchvision/04, Classification models and the weights API. Runs on its own; needs torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t04_models.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import inspect

import torchvision.models as models


def registry(module: str = "classification", include: str = "", exclude: str = "") -> dict:
    """`list_models` lists builder names, filtered by sub-package and glob patterns.

    Every builder is registered under its function name, so `get_model(name)`
    and `get_model_builder(name)` work from a string, which is what config files
    and command-line tools need.
    """
    modules = {
        "classification": models,
        "detection": models.detection,
        "segmentation": models.segmentation,
        "video": models.video,
        "optical_flow": models.optical_flow,
    }
    names = models.list_models(
        module=modules[module], include=include or None, exclude=exclude or None
    )
    counts = {k: len(models.list_models(module=m)) for k, m in modules.items()}
    # The quantized models are registered too, but they are built on the
    # deprecated torch.ao.quantization (coverage.md, Excluded); torchao replaces them.
    counts["quantization (excluded)"] = len(models.list_models(module=models.quantization))
    builder = models.get_model_builder(names[0]) if names else None
    return {
        "names": names,
        "models per sub-package": counts,
        "all registered": len(models.list_models()),
        "first builder": f"{builder.__module__}.{builder.__name__}" if builder else None,
        "its signature": str(inspect.signature(builder)) if builder else None,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(registry())
