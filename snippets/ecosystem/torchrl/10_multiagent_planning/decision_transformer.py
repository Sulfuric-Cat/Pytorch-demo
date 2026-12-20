"""Decision Transformer actors

From torch-tour torchrl/10, Multi-agent, planning and model-based tools. Runs on its own; needs torch, torchrl.

Generated from src/torch_tour/ecosystem/torchrl/t10_multiagent_planning.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchrl.modules as rl_modules


class Unavailable(RuntimeError):
    """A feature cannot run on this machine. `reason` says why, `fix` how to enable it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(reason if not fix else f"{reason} {fix}")
        self.reason = reason
        self.fix = fix


def decision_transformer(context: int = 10) -> dict[str, Any]:
    """Sequence models that act by conditioning on the return to reach.

    DecisionTransformer wraps a small GPT-2 from Hugging Face transformers
    (an extra dependency) over interleaved (return-to-go, state, action)
    tokens; DTActor predicts actions offline, OnlineDTActor a distribution
    for online fine-tuning.
    """
    small = {"n_embd": 32, "n_layer": 1, "n_head": 1, "n_inner": 64}
    try:
        config = rl_modules.DecisionTransformer.DTConfig(**small)
        model = rl_modules.DecisionTransformer(state_dim=4, action_dim=2, config=config)
        dt_actor = rl_modules.DTActor(4, 2, transformer_config=small)
        online = rl_modules.OnlineDTActor(4, 2, transformer_config=small)
    except ImportError as err:
        # The modules import transformers lazily, at construction time.
        raise Unavailable(str(err), "Install transformers.") from err
    obs, act, rtg = (
        torch.randn(1, context, 4),
        torch.randn(1, context, 2),
        torch.randn(1, context, 1),
    )
    with torch.no_grad():
        hidden = model(obs, act, rtg)
    return {
        "hidden states": tuple(hidden.shape),
        "DTActor parameters": sum(p.numel() for p in dt_actor.parameters()),
        "OnlineDTActor parameters": sum(p.numel() for p in online.parameters()),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(decision_transformer())
