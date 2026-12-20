"""Forward passes on small configurations

From torch-tour torchaudio/04, Models, losses and alignment. Runs on its own; needs torch, torchaudio.

Generated from src/torch_tour/ecosystem/torchaudio/t04_models.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import torch
import torchaudio.models as M
from torch import nn


def _count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


_CONV = [(16, 10, 5), (16, 3, 2), (16, 2, 2)]  # a 3-layer version of wav2vec 2.0's feature CNN


_W2V = {
    "extractor_mode": "group_norm",
    "extractor_conv_layer_config": _CONV,
    "extractor_conv_bias": False,
    "encoder_embed_dim": 32,
    "encoder_projection_dropout": 0.0,
    "encoder_pos_conv_kernel": 16,
    "encoder_pos_conv_groups": 4,
    "encoder_num_layers": 2,
    "encoder_num_heads": 4,
    "encoder_attention_dropout": 0.0,
    "encoder_ff_interm_features": 64,
    "encoder_ff_interm_dropout": 0.0,
    "encoder_dropout": 0.0,
    "encoder_layer_norm_first": False,
    "encoder_layer_drop": 0.0,
}


def _shape(x: Any) -> Any:
    if isinstance(x, torch.Tensor):
        return tuple(x.shape)
    if isinstance(x, list | tuple):
        return [_shape(v) for v in x]
    return x


def _wav2vec2() -> dict[str, Any]:
    model = M.wav2vec2_model(**_W2V, aux_num_out=29)
    audio = torch.randn(2, 16000)
    # The second clip is shorter: lengths mark its padding so it is masked out.
    logits, lengths = model(audio, torch.tensor([16000, 12000]))
    layers, _ = model.extract_features(audio)
    return {
        "model": model,
        "input": "audio (2, 16000) + lengths",
        "output": f"logits {_shape(logits)}, lengths {lengths.tolist()}",
        "extract_features": f"{len(layers)} layers of {_shape(layers[0])}",
        "is a Wav2Vec2Model": isinstance(model, M.Wav2Vec2Model),
    }


def _wavlm() -> dict[str, Any]:
    model = M.wavlm_model(**_W2V, encoder_num_buckets=32, encoder_max_distance=64, aux_num_out=None)
    features, _ = model(torch.randn(1, 16000))
    return {"model": model, "input": "audio (1, 16000)", "output": f"features {_shape(features)}"}


def _hubert_pretrain() -> dict[str, Any]:
    masking = {
        "mask_prob": 0.5,
        "mask_selection": "static",
        "mask_other": 0.0,
        "mask_length": 2,
        "no_mask_overlap": False,
        "mask_min_space": 1,
        "mask_channel_prob": 0.0,
        "mask_channel_selection": "static",
        "mask_channel_other": 0.0,
        "mask_channel_length": 4,
        "no_mask_channel_overlap": False,
        "mask_channel_min_space": 1,
    }
    model = M.hubert_pretrain_model(
        **_W2V,
        **masking,
        skip_masked=False,
        skip_nomask=False,
        num_classes=10,
        final_dim=16,
        feature_grad_mult=None,
    )
    # One pseudo-label (a k-means cluster id in real pretraining) per output frame.
    labels = torch.randint(0, 10, (1, 799))
    masked, unmasked, penalty = model(torch.randn(1, 16000), labels, torch.tensor([16000]))
    return {
        "model": model,
        "input": "audio (1, 16000) + 799 frame labels",
        "output": f"logits on masked frames {_shape(masked)}, on unmasked {_shape(unmasked)}, "
        f"feature penalty {float(penalty):.3f}",
        "is a HuBERTPretrainModel": isinstance(model, M.HuBERTPretrainModel),
    }


def _conformer() -> dict[str, Any]:
    model = M.Conformer(
        input_dim=40, num_heads=4, ffn_dim=64, num_layers=2, depthwise_conv_kernel_size=7
    )
    out, lengths = model(torch.randn(2, 50, 40), torch.tensor([50, 30]))
    return {
        "model": model,
        "input": "features (2, 50, 40) + lengths",
        "output": f"{_shape(out)}, lengths {lengths.tolist()}",
    }


def _emformer() -> dict[str, Any]:
    model = M.Emformer(
        input_dim=32,
        num_heads=4,
        ffn_dim=64,
        num_layers=2,
        segment_length=4,
        right_context_length=1,
    )
    # Training: the whole utterance at once; the right context frames are dropped.
    out, _ = model(torch.randn(1, 21, 32), torch.tensor([21]))
    # Streaming: one segment plus its right context, carrying state between calls.
    chunk, _, state = model.infer(torch.randn(1, 5, 32), torch.tensor([5]), None)
    chunk2, _, _ = model.infer(torch.randn(1, 5, 32), torch.tensor([5]), state)
    return {
        "model": model,
        "input": "(1, 21, 32) at once, or 5-frame chunks to infer",
        "output": f"forward {_shape(out)}; infer chunk {_shape(chunk)} then {_shape(chunk2)}",
    }


def _conv_tasnet() -> dict[str, Any]:
    model = M.ConvTasNet(
        num_sources=2,
        enc_num_feats=64,
        msk_num_feats=32,
        msk_num_hidden_feats=64,
        msk_num_layers=2,
        msk_num_stacks=1,
    )
    return {
        "model": model,
        "input": "mixture (1, 1, 8000)",
        "output": f"sources {_shape(model(torch.randn(1, 1, 8000)))}",
    }


def _hdemucs() -> dict[str, Any]:
    # nfft and depth must fit together: each layer divides the frequency axis by 4.
    model = M.HDemucs(sources=["drums", "bass"], channels=4, nfft=256, depth=4)
    out = model(torch.randn(1, 2, 16000))
    return {
        "model": model,
        "input": "stereo mix (1, 2, 16000)",
        "output": f"(batch, source, channel, time) {_shape(out)}",
    }


def _tacotron2() -> dict[str, Any]:
    model = M.Tacotron2(
        n_symbol=20,
        symbol_embedding_dim=32,
        encoder_embedding_dim=32,
        decoder_rnn_dim=64,
        attention_rnn_dim=64,
        attention_hidden_dim=16,
        prenet_dim=32,
        postnet_embedding_dim=32,
        n_mels=40,
        decoder_max_step=20,
    )
    tokens = torch.randint(1, 20, (1, 12))
    # Teacher forcing for training: the target mel frames are given.
    _mel_before_postnet, post, gate, align = model(
        tokens, torch.tensor([12]), torch.randn(1, 40, 30), torch.tensor([30])
    )
    # infer decodes autoregressively until the gate says "stop"; with random
    # weights it stops at once or runs to decoder_max_step.
    gen, _lengths, _ = model.infer(tokens)
    return {
        "model": model,
        "input": "12 symbol ids (+ 30 target mel frames)",
        "output": (
            f"mel {_shape(post)}, gate {_shape(gate)}, alignment {_shape(align)}; "
            f"infer {_shape(gen)}"
        ),
    }


def _wavernn() -> dict[str, Any]:
    model = M.WaveRNN(
        upsample_scales=[4, 4, 4],
        n_classes=256,
        hop_length=64,
        n_res_block=2,
        n_rnn=32,
        n_fc=32,
        n_freq=40,
        n_hidden=16,
        n_output=16,
    )
    out = model(torch.randn(1, 1, 64 * 6), torch.randn(1, 1, 40, 10))
    audio, _ = model.infer(torch.randn(1, 40, 10))
    return {
        "model": model,
        "input": "waveform (1, 1, 384) + mel (1, 1, 40, 10)",
        "output": f"class logits {_shape(out)}; infer audio {_shape(audio)}",
    }


def _deepspeech() -> dict[str, Any]:
    model = M.DeepSpeech(n_feature=40, n_hidden=64, n_class=29)
    return {
        "model": model,
        "input": "features (2, 1, 50, 40)",
        "output": f"{_shape(model(torch.randn(2, 1, 50, 40)))}",
    }


def _wav2letter() -> dict[str, Any]:
    model = M.Wav2Letter(num_classes=29, input_type="mfcc", num_features=13)
    return {
        "model": model,
        "input": "MFCC (2, 13, 100)",
        "output": f"{_shape(model(torch.randn(2, 13, 100)))}",
    }


def _squim() -> dict[str, Any]:
    model = M.squim_objective_model(
        feat_dim=32,
        win_len=32,
        d_model=32,
        nhead=2,
        hidden_dim=32,
        num_blocks=1,
        rnn_type="LSTM",
        chunk_size=16,
    )
    stoi, pesq, si_sdr = model(torch.randn(1, 16000))
    is_class = isinstance(model, M.SquimObjective)
    return {
        "model": model,
        "input": "speech (1, 16000), no reference needed",
        "output": (
            f"STOI {_shape(stoi)}, PESQ {_shape(pesq)}, SI-SDR {_shape(si_sdr)}; "
            f"SquimObjective: {is_class}"
        ),
    }


def _squim_subjective() -> dict[str, Any]:
    # The subjective model wraps a full WavLM base encoder; small heads keep the rest tiny.
    model = M.squim_subjective_model(ssl_type="wavlm_base", feat_dim=768, proj_dim=32, att_dim=5)
    score = model(torch.randn(1, 16000), torch.randn(1, 16000))
    return {
        "model": model,
        "input": "speech (1, 16000) + any clean reference (1, 16000)",
        "output": (
            f"MOS estimate {_shape(score)}; SquimSubjective: {isinstance(model, M.SquimSubjective)}"
        ),
    }


SMALL_MODELS: dict[str, Callable[[], dict[str, Any]]] = {
    "Wav2Vec2Model (wav2vec2_model)": _wav2vec2,
    "WavLM (wavlm_model)": _wavlm,
    "HuBERTPretrainModel (hubert_pretrain_model)": _hubert_pretrain,
    "Conformer": _conformer,
    "Emformer": _emformer,
    "ConvTasNet": _conv_tasnet,
    "HDemucs": _hdemucs,
    "Tacotron2": _tacotron2,
    "WaveRNN": _wavernn,
    "DeepSpeech": _deepspeech,
    "Wav2Letter": _wav2letter,
    "SquimObjective (squim_objective_model)": _squim,
    "SquimSubjective (squim_subjective_model)": _squim_subjective,
}


# Left out of "all": it always contains a full WavLM base encoder (94 M parameters).
HEAVY = ("SquimSubjective (squim_subjective_model)",)


def forward_passes(names: str = "all", seed: int = 0) -> list[dict[str, Any]]:
    """Build each model small, run one forward pass on random input, report shapes.

    Shapes are the contract of a model: what layout it wants (batch, channel,
    time? or batch, time, feature?), and what it returns (often a tuple with
    output lengths, because padding has to be tracked through convolutions).
    `names` is "all" (everything except HEAVY) or a comma-separated list of
    SMALL_MODELS keys.
    """
    chosen = (
        [n for n in SMALL_MODELS if n not in HEAVY]
        if names == "all"
        else [n.strip() for n in names.split(",")]
    )
    rows = []
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(seed)
        for name in chosen:
            start = time.perf_counter()
            result = SMALL_MODELS[name]()
            # The builders return the model too, for counting; it is not table material.
            model = result.pop("model")
            rows.append(
                {
                    "model": name,
                    "class": type(model).__name__,
                    "parameters": _count(model),
                    **result,
                    "build + forward (ms)": round(1000 * (time.perf_counter() - start)),
                }
            )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(forward_passes())
