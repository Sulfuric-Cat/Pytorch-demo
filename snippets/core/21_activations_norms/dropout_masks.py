"""Dropout masks and the scaling that keeps the expectation

From torch-tour core/21, Activations, normalization, dropout and linear layers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t21_activations_norms.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def dropout_masks(p: float = 0.5, seed: int = 0) -> dict[str, Any]:
    """What each dropout layer zeroes, shown on an input of all ones.

    Survivors are multiplied by 1 / (1 - p) during training, so the expected
    value of every unit is unchanged and nothing has to be rescaled at test
    time. The channel-wise variants drop whole feature maps, because
    neighbouring pixels are so correlated that dropping single ones does little.
    """
    torch.manual_seed(seed)
    ones = torch.ones(8, 8)
    channels = torch.ones(1, 8, 8)  # (N, C, L): 8 channels of length 8
    layers = {
        "Dropout: single elements": (nn.Dropout(p), ones),
        "Dropout1d: whole channels (rows)": (nn.Dropout1d(p), channels),
        "AlphaDropout": (nn.AlphaDropout(p), ones),
        "FeatureAlphaDropout: whole channels": (nn.FeatureAlphaDropout(p), channels),
    }
    masks = {name: layer(x).reshape(8, 8) for name, (layer, x) in layers.items()}

    plain = masks["Dropout: single elements"]
    big = nn.Dropout(p)(torch.ones(100_000))
    # AlphaDropout is built for SELU networks: it sets dropped units to SELU's
    # negative saturation value and then rescales, so that a standard-normal
    # input keeps mean 0 and variance 1.
    normal = torch.randn(100_000)
    alpha_out = nn.AlphaDropout(p)(normal)
    plain_out = nn.Dropout(p)(normal)

    images = torch.ones(1, 6, 4, 4)
    volumes = torch.ones(1, 6, 2, 4, 4)
    drop2d, drop3d = nn.Dropout2d(p), nn.Dropout3d(p)
    kept2d = drop2d(images).flatten(2).amax(dim=2)[0] > 0
    kept3d = drop3d(volumes).flatten(2).amax(dim=2)[0] > 0

    layer = nn.Dropout(p)
    x = torch.ones(1000)
    facts = {
        "value of a surviving unit; 1 / (1 - p)": (float(plain.max()), 1 / (1 - p) if p < 1 else 0),
        "mean of 100000 units after dropout (expectation 1)": float(big.mean()),
        "share of units dropped": float((big == 0).float().mean()),
        "Dropout2d: channels kept out of 6": int(kept2d.sum()),
        "Dropout3d: channels kept out of 6": int(kept3d.sum()),
        "AlphaDropout on N(0,1): mean, std": (float(alpha_out.mean()), float(alpha_out.std())),
        "Dropout on N(0,1): mean, std": (float(plain_out.mean()), float(plain_out.std())),
        "eval(): dropout is the identity": bool(torch.equal(layer.eval()(x), x)),
        # The functional form does not know about model.eval(): its `training`
        # flag defaults to True, so it keeps dropping at inference unless you
        # pass training=self.training.
        "F.dropout(x) default drops (training=True)": bool((F.dropout(x, p) == 0).any()),
        "F.dropout(x, training=False) is the identity": bool(
            torch.equal(F.dropout(x, p, training=False), x)
        ),
        # The alpha variants default the other way round.
        "F.alpha_dropout(x) default is the identity (training=False)": bool(
            torch.equal(F.alpha_dropout(x, p), x)
        ),
    }
    functional = {
        "F.dropout1d": tuple(F.dropout1d(channels, p, training=True).shape),
        "F.dropout2d": tuple(F.dropout2d(images, p, training=True).shape),
        "F.dropout3d": tuple(F.dropout3d(volumes, p, training=True).shape),
        "F.feature_alpha_dropout": tuple(F.feature_alpha_dropout(channels, p, training=True).shape),
    }
    return {"masks": masks, "facts": facts, "functional forms keep the shape": functional}


if __name__ == "__main__":
    from pprint import pprint

    pprint(dropout_masks())
