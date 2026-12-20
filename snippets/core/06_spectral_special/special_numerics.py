"""Why the special variants exist: accuracy at the extremes

From torch-tour core/06, FFT, signal windows and special functions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t06_spectral_special.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch

SP = torch.special


def special_numerics() -> list[dict[str, Any]]:
    """The naive formula next to the special function, where the naive one breaks.

    Most of `torch.special` is not new mathematics. It is known functions
    rearranged so that they neither overflow, underflow nor cancel.
    """
    f32 = torch.float32

    def t(value: float) -> torch.Tensor:
        return torch.tensor(value, dtype=f32)

    logits = torch.tensor([0.0, 1000.0], dtype=f32)
    cases = {
        # 1 + 1e-10 rounds to exactly 1 in float32, so the naive log returns 0.
        "log1p(1e-10)  vs  log(1 + 1e-10)": (SP.log1p(t(1e-10)), torch.log(1 + t(1e-10))),
        "expm1(1e-10)  vs  exp(1e-10) - 1": (SP.expm1(t(1e-10)), torch.exp(t(1e-10)) - 1),
        # erf(5) rounds to 1, so 1 - erf loses everything; erfc keeps the tail.
        "erfc(5)  vs  1 - erf(5)": (SP.erfc(t(5.0)), 1 - SP.erf(t(5.0))),
        # erfc(15) underflows to 0; the scaled erfcx is still an ordinary number.
        "erfcx(15)  vs  exp(15²) * erfc(15)": (
            SP.erfcx(t(15.0)),
            torch.exp(t(225.0)) * SP.erfc(t(15.0)),
        ),
        # The log-probability far in the tail of a normal distribution.
        "log_ndtr(-40)  vs  log(ndtr(-40))": (SP.log_ndtr(t(-40.0)), torch.log(SP.ndtr(t(-40.0)))),
        # 0 * log(0) should be 0 in an entropy sum, not nan.
        "xlogy(0, 0)  vs  0 * log(0)": (SP.xlogy(t(0.0), t(0.0)), t(0.0) * torch.log(t(0.0))),
        "xlog1py(0, -1)  vs  0 * log1p(-1)": (
            SP.xlog1py(t(0.0), t(-1.0)),
            t(0.0) * torch.log1p(t(-1.0)),
        ),
        # I0 grows like exp(x) and overflows; the scaled version does not.
        "log(i0e(100)) + 100  vs  log(i0(100))": (
            torch.log(SP.i0e(t(100.0))) + 100,
            torch.log(SP.i0(t(100.0))),
        ),
        # exp(1000) overflows inside the naive forms.
        "logsumexp([0, 1000])  vs  log(sum(exp(...)))": (
            SP.logsumexp(logits, dim=0),
            torch.log(torch.exp(logits).sum()),
        ),
        "log_softmax([0, 1000])[0]  vs  log(softmax(...))[0]": (
            SP.log_softmax(logits, dim=0)[0],
            torch.log(SP.softmax(logits, dim=0))[0],
        ),
        # Γ(40) = 39! does not fit in float32; its logarithm is a small number.
        "gammaln(40)  vs  log(1 * 2 * ... * 39)": (
            SP.gammaln(t(40.0)),
            torch.log(torch.arange(1, 40, dtype=f32).prod()),
        ),
        # logit(1) is inf; eps clamps the input into [eps, 1 - eps] first.
        "logit(1, eps=1e-6)  vs  logit(1)": (SP.logit(t(1.0), eps=1e-6), SP.logit(t(1.0))),
    }
    return [
        {"comparison": name, "special function": float(good), "naive formula": float(naive)}
        for name, (good, naive) in cases.items()
    ]


if __name__ == "__main__":
    from pprint import pprint

    pprint(special_numerics())
