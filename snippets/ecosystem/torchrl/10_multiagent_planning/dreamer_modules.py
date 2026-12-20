"""Dreamer's building blocks, run once

From torch-tour torchrl/10, Multi-agent, planning and model-based tools. Runs on its own; needs torch, torchrl.

Generated from src/torch_tour/ecosystem/torchrl/t10_multiagent_planning.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchrl.data as rl_data
import torchrl.modules as rl_modules


def dreamer_modules(batch: int = 4, image: int = 64) -> dict[str, Any]:
    """The pieces of a Dreamer world model and actor, on random data.

    The RSSM keeps a deterministic belief (a GRU state) and a stochastic state;
    the prior predicts the next state from the action alone (imagination),
    the posterior corrects it with the encoded observation, the decoder
    reconstructs the image and the actor acts from (state, belief). Training
    them is beyond a CPU demo; their shapes are the interface.
    """
    torch.manual_seed(0)
    # Small sizes (state 8, belief 32) keep the demo instant; Dreamer uses
    # about 30 and 200.
    spec = rl_data.Bounded(-1.0, 1.0, shape=(2,))
    prior = rl_modules.RSSMPrior(spec, hidden_dim=32, rnn_hidden_dim=32, state_dim=8, action_dim=2)
    posterior = rl_modules.RSSMPosterior(
        hidden_dim=32, state_dim=8, rnn_hidden_dim=32, obs_embed_dim=256
    )
    encoder = rl_modules.ObsEncoder(channels=8, num_layers=4, in_channels=3)
    decoder = rl_modules.ObsDecoder(channels=8, num_layers=4, latent_dim=8 + 32)
    actor = rl_modules.DreamerActor(out_features=2, depth=2, num_cells=32)
    state, belief, action = torch.zeros(batch, 8), torch.zeros(batch, 32), torch.zeros(batch, 2)
    pixels = torch.rand(batch, 3, image, image)
    with torch.no_grad():
        _, prior_std, prior_state, next_belief = prior(state, belief, action)
        embedding = encoder(pixels)
        _, post_std, post_state = posterior(next_belief, embedding)
        reconstruction = decoder(post_state, next_belief)
        loc, scale = actor(post_state, next_belief)
    return {
        "pixels": tuple(pixels.shape),
        "RSSMPrior -> state, belief": (tuple(prior_state.shape), tuple(next_belief.shape)),
        "ObsEncoder embedding": tuple(embedding.shape),
        "RSSMPosterior -> state": tuple(post_state.shape),
        "ObsDecoder reconstruction": tuple(reconstruction.shape),
        "DreamerActor -> loc, scale": (tuple(loc.shape), tuple(scale.shape)),
        "scales are positive": bool(
            (prior_std > 0).all() and (post_std > 0).all() and (scale > 0).all()
        ),
        "parameters": {
            type(m).__name__: sum(p.numel() for p in m.parameters())
            for m in (prior, posterior, encoder, decoder, actor)
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(dreamer_modules())
