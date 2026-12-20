"""MCTS scores

From torch-tour torchrl/10, Multi-agent, planning and model-based tools. Runs on its own; needs tensordict, torch, torchrl.

Generated from src/torch_tour/ecosystem/torchrl/t10_multiagent_planning.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import torch
import torchrl.modules.mcts as mcts


def mcts_scores(c: float = 1.4) -> dict[str, Any]:
    """Rank the children of a search-tree node.

    Each score trades exploitation (win_count / visits) against an
    exploration bonus. TorchRL's UCBScore uses c * sqrt(N) / (1 + n), not the
    textbook UCB1 term c * sqrt(ln N / n); PUCTScore (AlphaZero) also weights
    the bonus by the policy's prior. MCTSScores lists the built-in scores
    with their default constants.
    """
    # One node with four children: their statistics side by side.
    node = tensordict.TensorDict(
        win_count=torch.tensor([3.0, 5.0, 0.0, 1.0]),
        visits=torch.tensor([5.0, 10.0, 1.0, 2.0]),
        total_visits=torch.tensor(18.0),
        prior_prob=torch.tensor([0.1, 0.2, 0.3, 0.4]),
    )
    ucb = mcts.UCBScore(c=c)(node.clone())["score"]
    puct = mcts.PUCTScore(c=c)(node.clone())["score"]
    return {
        "mean value (win_count / visits)": node["win_count"] / node["visits"],
        "UCBScore": ucb,
        "PUCTScore": puct,
        "UCB picks child": int(ucb.argmax()),
        "PUCT picks child": int(puct.argmax()),
        "both are MCTSScore": all(
            isinstance(s, mcts.MCTSScore) for s in (mcts.UCBScore(c=c), mcts.PUCTScore(c=c))
        ),
        "MCTSScores members": {s.name: str(s.value.func.__name__) for s in mcts.MCTSScores},
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(mcts_scores())
