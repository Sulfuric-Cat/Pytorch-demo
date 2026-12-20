"""Things not to use

From torch-tour core/49, Testing, monitoring and logging. Runs on its own; needs only the standard library.

Generated from src/torch_tour/core/t49_testing_logging.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations


def testing_replacements() -> list[dict[str, str]]:
    """Older or internal comparison helpers, and what replaces them."""
    return [
        {
            "instead of": "torch.testing.assert_allclose",
            "use": "torch.testing.assert_close",
            # Deprecated since 1.12: equal_nan=True by default and no dtype or
            # device checks, which hid real bugs.
            "why": "deprecated since 1.12; looser defaults (NaN equal, no dtype check)",
        },
        {
            "instead of": "torch.allclose in a test",
            "use": "torch.testing.assert_close",
            "why": "allclose returns a bool and says nothing about which element failed",
        },
        {
            "instead of": "torch.testing.FileCheck",
            "use": "string checks on the text you want to inspect",
            # It exists in the package but is not on the torch.testing page;
            # it checks TorchScript IR text, which this project does not use.
            "why": "undocumented; built to check TorchScript graph text",
        },
        {
            "instead of": "functools.partial(assert_close, rtol=0, atol=0)",
            "use": "exactly that, when you mean equality",
            "why": "the docs recommend partial() for project-wide settings",
        },
    ]


if __name__ == "__main__":
    from pprint import pprint

    pprint(testing_replacements())
