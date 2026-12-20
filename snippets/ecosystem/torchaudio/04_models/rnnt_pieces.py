"""RNN-T pieces: transcribe, predict, join, streaming and the loss

From torch-tour torchaudio/04, Models, losses and alignment. Runs on its own; needs torch, torchaudio.

Generated from src/torch_tour/ecosystem/torchaudio/t04_models.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchaudio.functional as F
import torchaudio.models as M
import torchaudio.transforms as T

_RNNT = {
    "input_dim": 40,
    "encoding_dim": 32,
    "num_symbols": 8,
    "segment_length": 4,
    "right_context_length": 1,
    "time_reduction_input_dim": 40,
    "time_reduction_stride": 2,
    "transformer_num_heads": 2,
    "transformer_ffn_dim": 32,
    "transformer_num_layers": 2,
    "transformer_dropout": 0.0,
    "transformer_activation": "relu",
    "transformer_left_context_length": 8,
    "transformer_max_memory_size": 0,
    "transformer_weight_init_scale_strategy": "depthwise",
    "transformer_tanh_on_mem": True,
    "symbol_embedding_dim": 16,
    "num_lstm_layers": 1,
    "lstm_layer_norm": True,
    "lstm_layer_norm_epsilon": 1e-5,
    "lstm_dropout": 0.0,
}


# RNNTBeamSearch assumes the blank is the LAST symbol (it splits the joiner
# output into [:-1] tokens and [-1] blank), whatever `blank` it is given; the
# pretrained bundles follow that convention too. Use the same index for the
# loss and the predictor's start symbol.
BLANK = _RNNT["num_symbols"] - 1


def _shape(x: Any) -> Any:
    if isinstance(x, torch.Tensor):
        return tuple(x.shape)
    if isinstance(x, list | tuple):
        return [_shape(v) for v in x]
    return x


def rnnt_pieces(seed: int = 0) -> dict[str, Any]:
    """What RNNT.forward is made of, and the streaming path.

    transcribe encodes audio features (with time reduction), predict encodes
    the previous tokens, join combines every frame with every token position
    into a (frames, tokens + 1, symbols) lattice of logits; that lattice is
    what rnnt_loss consumes. transcribe_streaming and RNNTBeamSearch.infer
    process one chunk (segment_length + right_context_length input frames) at
    a time, carrying state.
    """
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(seed)
        rnnt = M.emformer_rnnt_model(**_RNNT).eval()
        features = torch.randn(1, 40, 40)
        tokens = torch.tensor([[3, 1, 4, 1]])
        encoded, encoded_lengths = rnnt.transcribe(features, torch.tensor([40]))
        # Blank in front: position u of the lattice has seen u tokens.
        history = torch.tensor([[BLANK, 3, 1, 4, 1]])
        predicted, predicted_lengths, _ = rnnt.predict(history, torch.tensor([5]), None)
        logits, _, _ = rnnt.join(encoded, encoded_lengths, predicted, predicted_lengths)
        chunk, _, state = rnnt.transcribe_streaming(torch.randn(1, 5, 40), torch.tensor([5]), None)
        search = M.RNNTBeamSearch(rnnt, blank=BLANK)
        hypotheses, search_state = search.infer(torch.randn(5, 40), torch.tensor(5), beam_width=3)
        hypotheses, _ = search.infer(
            torch.randn(5, 40),
            torch.tensor(5),
            beam_width=3,
            state=search_state,
            hypothesis=hypotheses,
        )
        frames = encoded_lengths.int()
        lengths = torch.tensor([4], dtype=torch.int32)
        loss = F.rnnt_loss(logits, tokens.int(), frames, lengths, blank=BLANK)
        loss_t = T.RNNTLoss(blank=BLANK)(logits, tokens.int(), frames, lengths)
    tokens_out, predictor_out, _states, score = hypotheses[0]
    return {
        "transcribe output (batch, frames / 2, dim)": _shape(encoded),
        "predict output (batch, tokens + 1, dim)": _shape(predicted),
        "join logits (batch, frames, tokens + 1, symbols)": _shape(logits),
        "transcribe_streaming chunk of 5 frames": _shape(chunk),
        "streaming state entries": len(state),
        "Hypothesis = (tokens, predictor output, state, score)": (
            f"{tokens_out}, {_shape(predictor_out)}, ..., {score:.2f}"
        ),
        "rnnt_loss": round(float(loss), 4),
        "RNNTLoss transform equals": bool(torch.allclose(loss, loss_t)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(rnnt_pieces())
