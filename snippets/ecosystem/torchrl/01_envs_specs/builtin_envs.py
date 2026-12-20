"""The pure-torch built-in environments

From torch-tour torchrl/01, Specs and environments. Runs on its own; needs torch, torchrl.

Generated from src/torch_tour/ecosystem/torchrl/t01_envs_specs.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchrl.envs as rl_envs


def _keys(td: Any) -> list[str]:
    return sorted(".".join(k) if isinstance(k, tuple) else k for k in td.keys(True, True))


def _absolute_boards(boards: torch.Tensor, turns: torch.Tensor) -> torch.Tensor:
    """Turn TicTacToeEnv's relative boards into 0 empty, 1 player 0, 2 player 1.

    The env stores the board from the point of view of the player to move:
    -1 is empty, 1 that player's marks, 0 the opponent's. After a move it
    flips 0 and 1, so the marks of the player who just moved (turn t) are the
    0 entries of the next board.
    """
    mover = turns.view(-1, 1, 1)
    own_zero = boards == 0
    player0 = torch.where(mover == 0, own_zero, boards == 1)
    return torch.where(boards == -1, 0, torch.where(player0, 1, 2))


def builtin_envs(steps: int = 100, seed: int = 0) -> dict[str, Any]:
    """PendulumEnv, TicTacToeEnv and FinancialRegimeEnv: no simulator package needed.

    All three are written in plain torch, which also makes them stateless:
    the whole state travels in the TensorDict, so they batch for free.
    """
    out: dict[str, Any] = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        pendulum = rl_envs.PendulumEnv(seed=seed)
        # PendulumEnv never sets done; time limits come from a StepCounter
        # transform (torchrl/02). Without break, rollout runs all steps.
        swing = pendulum.rollout(steps)
        out["pendulum"] = {
            "theta": swing["next", "th"],
            "theta_dot": swing["next", "thdot"],
            "torque": swing["action"].squeeze(-1),
            "reward": swing["next", "reward"].squeeze(-1),
            "keys": _keys(swing["next"]),
        }

        game = rl_envs.TicTacToeEnv()
        play = game.rollout(9, break_when_any_done=True)
        out["tictactoe"] = {
            "boards": _absolute_boards(play["next", "board"], play["turn"].squeeze(-1)),
            "turns": play["turn"].squeeze(-1).tolist(),
            "actions": play["action"].tolist(),
            "rewards": {
                "player0": play["next", "player0", "reward"].squeeze(-1).tolist(),
                "player1": play["next", "player1", "reward"].squeeze(-1).tolist(),
            },
            "legal moves at start (mask)": int(play["mask"][0].sum()),
        }

        market = rl_envs.FinancialRegimeEnv(seed=seed)
        trade = market.rollout(min(steps, 60), break_when_any_done=True)
        out["financial"] = {
            "price": trade["next", "price_history"][:, -1],
            "holding": trade["next", "current_holdings"].squeeze(-1).float(),
            "action": trade["action"].squeeze(-1),
            "reward": trade["next", "reward"].squeeze(-1),
        }
    out["make_composite_from_td(pendulum reset)"] = sorted(
        rl_envs.make_composite_from_td(pendulum.reset()).keys()
    )
    out["get_available_libraries()"] = rl_envs.get_available_libraries()
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(builtin_envs())
