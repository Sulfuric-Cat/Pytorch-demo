"""The attribution class hierarchy

From torch-tour captum/01, Gradient-based attribution. Runs on its own; needs captum.

Generated from src/torch_tour/ecosystem/captum/t01_gradient_attribution.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import captum.attr as attr


def class_hierarchy() -> dict[str, Any]:
    """Every public attribution class in captum.attr and the base class it extends.

    Captum sorts its algorithms by what they explain and how: primary methods
    (GradientAttribution, PerturbationAttribution) explain the model output in
    terms of the input, LayerAttribution in terms of a hidden layer, and
    NeuronAttribution explains one hidden unit. Knowing the base class tells
    you the shape of `attribute`'s result before reading its docs.
    """
    bases = {
        attr.Attribution,
        attr.GradientAttribution,
        attr.PerturbationAttribution,
        attr.LayerAttribution,
        attr.NeuronAttribution,
    }
    edges = []
    rows = []
    for name in sorted(dir(attr)):
        cls = getattr(attr, name)
        if not (isinstance(cls, type) and issubclass(cls, attr.Attribution)):
            continue
        # The nearest captum ancestor is the first one in the method
        # resolution order that is itself an Attribution subclass.
        parents = [
            p.__name__ for p in cls.__bases__ if issubclass(p, attr.Attribution) and p is not cls
        ]
        edges += [(name, parent) for parent in parents]
        family = [b.__name__ for b in bases if issubclass(cls, b) and b is not attr.Attribution]
        rows.append({"class": name, "extends": ", ".join(parents), "families": ", ".join(family)})
    return {"edges": edges, "rows": rows, "base classes": sorted(b.__name__ for b in bases)}


if __name__ == "__main__":
    from pprint import pprint

    pprint(class_hierarchy())
