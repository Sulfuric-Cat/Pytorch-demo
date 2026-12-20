"""validate_args: catching bad parameters and bad values

From torch-tour core/08, Probability distributions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t08_distributions.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributions as D


def validate_args() -> dict[str, Any]:
    """What argument validation catches, and what happens without it.

    Validation is on by default and costs a few checks per call. Turning it
    off saves that time but turns mistakes into silent NaNs or wrong numbers.
    """
    out: dict[str, Any] = {}
    # The default is process-wide and other libraries change it: importing
    # torchrl switches it off, because its own distributions fail the checks.
    # So record what it was, switch it on for this demo, and put it back after.
    was_on = _validation_is_on()
    out["validation on when the demo started"] = was_on
    D.Distribution.set_default_validate_args(True)
    try:
        out.update(_validation_cases())
    finally:
        D.Distribution.set_default_validate_args(was_on)
    out["default restored"] = _validation_is_on() == was_on
    return out


def _validation_is_on() -> bool:
    """Whether the process-wide default validates, found by trying it: torch has
    a setter for the default but no public getter."""
    try:
        D.Normal(0.0, -1.0)
    except ValueError:
        return True
    return False


def _validation_cases() -> dict[str, Any]:
    """The cases of validate_args, run while the default is on."""
    out: dict[str, Any] = {}
    try:
        D.Normal(0.0, -1.0)
    except ValueError as err:
        out["Normal(0, -1)"] = "ValueError: " + str(err).split(", but")[0]
    try:
        D.Beta(2.0, 2.0).log_prob(torch.tensor(1.5))
    except ValueError as err:
        out["Beta(2, 2).log_prob(1.5)"] = "ValueError: " + str(err).split(", but")[0]

    # Per object: validate_args=False skips both checks.
    unchecked = D.Normal(0.0, -1.0, validate_args=False)
    out["Normal(0, -1, validate_args=False).log_prob(0)"] = unchecked.log_prob(torch.tensor(0.0))
    out["Beta(2, 2, validate_args=False).log_prob(1.5)"] = D.Beta(
        2.0, 2.0, validate_args=False
    ).log_prob(torch.tensor(1.5))
    # A value outside the support that gives a finite, meaningless number.
    out["Exponential(1, validate_args=False).log_prob(-2)"] = D.Exponential(
        1.0, validate_args=False
    ).log_prob(torch.tensor(-2.0))

    # Process-wide default, e.g. to switch all checks off for a production run.
    # (Running Python with -O switches it off too.)
    D.Distribution.set_default_validate_args(False)
    out["after set_default_validate_args(False): Normal(0, -1)"] = repr(D.Normal(0.0, -1.0))
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(validate_args())
