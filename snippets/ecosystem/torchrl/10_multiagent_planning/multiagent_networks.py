"""MultiAgentMLP and MultiAgentConvNet: shared or separate parameters

From torch-tour torchrl/10, Multi-agent, planning and model-based tools. Runs on its own; needs torch, torchrl.

Generated from src/torch_tour/ecosystem/torchrl/t10_multiagent_planning.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchrl.modules as rl_modules


def multiagent_networks(n_agents: int = 3, hidden: int = 32) -> list[dict[str, Any]]:
    """Four combinations of `centralized` and `share_params`.

    centralized=True lets each agent's output depend on all agents' inputs
    (a critic seeing everything, as in MAPPO); share_params=True uses one set
    of weights for every agent (homogeneous agents, n times fewer
    parameters). The test below changes agent 0's input only and checks which
    agents' outputs move.
    """
    torch.manual_seed(0)
    # A batch of 8 observations for every agent: (batch, agents, features).
    x = torch.randn(8, n_agents, 4)
    bumped = x.clone()
    bumped[:, 0] += 1.0
    rows = []
    for centralized in (False, True):
        for share in (True, False):
            net = rl_modules.MultiAgentMLP(
                n_agent_inputs=4,
                n_agent_outputs=2,
                n_agents=n_agents,
                centralized=centralized,
                share_params=share,
                depth=2,
                num_cells=hidden,
            )
            with torch.no_grad():
                moved = (net(bumped) - net(x)).abs().amax(dim=(0, 2)) > 1e-6
            rows.append(
                {
                    "network": "MultiAgentMLP",
                    "centralized": centralized,
                    "share_params": share,
                    "output shape": str(tuple(net(x).shape)),
                    "parameters": sum(p.numel() for p in net.parameters()),
                    "agents whose output changed when agent 0's input changed": moved.nonzero()
                    .flatten()
                    .tolist(),
                }
            )
    conv = rl_modules.MultiAgentConvNet(
        n_agents=n_agents,
        centralized=False,
        share_params=True,
        in_features=3,
        num_cells=[8, 8],
        kernel_sizes=3,
        strides=2,
    )
    images = torch.randn(2, n_agents, 3, 16, 16)
    rows.append(
        {
            "network": "MultiAgentConvNet",
            "centralized": False,
            "share_params": True,
            "output shape": str(tuple(conv(images).shape)),
            "parameters": sum(p.numel() for p in conv.parameters()),
            "agents whose output changed when agent 0's input changed": "-",
        }
    )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(multiagent_networks())
