"""torchaudio/04 · Models, losses and alignment.

torchaudio ships the architectures behind well-known speech systems:
wav2vec 2.0, HuBERT and WavLM encoders, Conformer and Emformer blocks, an
RNN-transducer for streaming recognition, ConvTasNet and Hybrid Demucs for
source separation, Tacotron2 and WaveRNN for synthesis, and the SQUIM quality
estimators. Here every one is built with random weights: the full-size
factories on the meta device (to count parameters without allocating them)
and small configurations for real forward passes. Then the losses and
alignment tools: RNN-T loss on a tiny model that learns one utterance, and CTC
forced alignment on a synthetic emission.

Docs: https://docs.pytorch.org/audio/stable/models.html
      https://docs.pytorch.org/audio/stable/functional.html#forced-alignment
      https://docs.pytorch.org/audio/stable/tutorials/ctc_forced_alignment_api_tutorial.html
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from typing import Any

import torch
from torch import nn

from torch_tour import training
from torch_tour.env import Unavailable, missing, optional_import
from torch_tour.registry import Api, Topic, demo

M = optional_import("torchaudio.models")
F = optional_import("torchaudio.functional")
T = optional_import("torchaudio.transforms")

_M = "maintenance"
_DOCS = "https://docs.pytorch.org/audio/stable"

# Factories that build a full-size model from a fixed configuration.
FACTORIES = [
    "wav2vec2_base",
    "wav2vec2_large",
    "wav2vec2_large_lv60k",
    "wav2vec2_xlsr_300m",
    "wav2vec2_xlsr_1b",
    "wav2vec2_xlsr_2b",
    "hubert_base",
    "hubert_large",
    "hubert_xlarge",
    "hubert_pretrain_base",
    "hubert_pretrain_large",
    "hubert_pretrain_xlarge",
    "wavlm_base",
    "wavlm_large",
    "conv_tasnet_base",
    "hdemucs_low",
    "hdemucs_medium",
    "hdemucs_high",
    "emformer_rnnt_base",
    "squim_objective_base",
    "squim_subjective_base",
]
# Factories that take every hyperparameter, and the model classes themselves.
CONFIGURABLE = [
    "wav2vec2_model",
    "hubert_pretrain_model",
    "wavlm_model",
    "emformer_rnnt_model",
    "squim_objective_model",
    "squim_subjective_model",
]
CLASSES = [
    "Wav2Vec2Model",
    "HuBERTPretrainModel",
    "Conformer",
    "ConvTasNet",
    "HDemucs",
    "Emformer",
    "RNNT",
    "RNNTBeamSearch",
    "Tacotron2",
    "WaveRNN",
    "DeepSpeech",
    "Wav2Letter",
    "SquimObjective",
    "SquimSubjective",
]

TOPIC = Topic(
    id="torchaudio/04",
    title="Models, losses and alignment",
    summary=(
        "Every model class and factory in torchaudio.models with random weights (parameter "
        "counts on the meta device, forward passes on small configurations), an RNN-T trained "
        "on one utterance with rnnt_loss and decoded with RNNTBeamSearch, and CTC forced "
        "alignment with forced_align and merge_tokens."
    ),
    requires=("lib:torchaudio",),
    apis=(
        *(Api(f"torchaudio.models.{name}", _M) for name in FACTORIES + CONFIGURABLE + CLASSES),
        Api("torchaudio.models.Wav2Vec2Model.extract_features", _M),
        Api("torchaudio.models.Emformer.infer", _M),
        Api("torchaudio.models.RNNT.transcribe", _M),
        Api("torchaudio.models.RNNT.transcribe_streaming", _M),
        Api("torchaudio.models.RNNT.predict", _M),
        Api("torchaudio.models.RNNT.join", _M),
        Api("torchaudio.models.RNNTBeamSearch.infer", _M),
        Api("torchaudio.models.Hypothesis", _M),
        Api("torchaudio.models.Tacotron2.infer", _M),
        Api("torchaudio.models.WaveRNN.infer", _M),
        Api("torchaudio.functional.rnnt_loss", _M),
        Api("torchaudio.transforms.RNNTLoss", _M),
        Api("torchaudio.functional.forced_align", _M),
        Api("torchaudio.functional.merge_tokens", _M),
        Api("torchaudio.functional.TokenSpan", _M),
        Api("torchaudio.functional.TokenSpan.token", _M),
        Api("torchaudio.functional.TokenSpan.start", _M),
        Api("torchaudio.functional.TokenSpan.end", _M),
        Api("torchaudio.functional.TokenSpan.score", _M),
    ),
    docs=(
        f"{_DOCS}/models.html",
        f"{_DOCS}/tutorials/ctc_forced_alignment_api_tutorial.html",
        f"{_DOCS}/tutorials/online_asr_tutorial.html",
    ),
)


def _count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _factories() -> dict[str, Callable[..., nn.Module]]:
    """Every fixed-configuration factory, by name (the same list as FACTORIES)."""
    return {
        "wav2vec2_base": M.wav2vec2_base,
        "wav2vec2_large": M.wav2vec2_large,
        "wav2vec2_large_lv60k": M.wav2vec2_large_lv60k,
        "wav2vec2_xlsr_300m": M.wav2vec2_xlsr_300m,
        "wav2vec2_xlsr_1b": M.wav2vec2_xlsr_1b,
        "wav2vec2_xlsr_2b": M.wav2vec2_xlsr_2b,
        "hubert_base": M.hubert_base,
        "hubert_large": M.hubert_large,
        "hubert_xlarge": M.hubert_xlarge,
        "hubert_pretrain_base": M.hubert_pretrain_base,
        "hubert_pretrain_large": M.hubert_pretrain_large,
        "hubert_pretrain_xlarge": M.hubert_pretrain_xlarge,
        "wavlm_base": M.wavlm_base,
        "wavlm_large": M.wavlm_large,
        "conv_tasnet_base": M.conv_tasnet_base,
        "hdemucs_low": M.hdemucs_low,
        "hdemucs_medium": M.hdemucs_medium,
        "hdemucs_high": M.hdemucs_high,
        "emformer_rnnt_base": M.emformer_rnnt_base,
        "squim_objective_base": M.squim_objective_base,
        "squim_subjective_base": M.squim_subjective_base,
    }


@demo("The model zoo: parameter counts without allocating weights", slow=True)
def model_zoo() -> list[dict[str, Any]]:
    """Build every full-size factory on the meta device and count its parameters.

    Under `torch.device("meta")` parameters get a shape but no storage, so even
    the 2-billion-parameter XLS-R model costs nothing to build. The HuBERT
    pretraining factories read tensor values in their constructor, which a
    meta tensor does not have; that failure is reported, not hidden.
    """
    rows = []
    for name, factory in _factories().items():
        kwargs: dict[str, Any] = {}
        if name.startswith("hdemucs"):
            kwargs["sources"] = ["drums", "bass", "other", "vocals"]
        if name == "emformer_rnnt_base":
            kwargs["num_symbols"] = 4097
        start = time.perf_counter()
        try:
            with torch.device("meta"):
                model = factory(**kwargs)
        except Exception as err:
            rows.append({"factory": name, "error": str(err).splitlines()[0][:80]})
            continue
        params = _count(model)
        rows.append(
            {
                "factory": name,
                "class": type(model).__name__,
                "parameters (M)": round(params / 1e6, 2),
                # float32 weights: 4 bytes each.
                "float32 size (MB)": round(params * 4 / 2**20),
                "build on meta (ms)": round(1000 * (time.perf_counter() - start), 1),
            }
        )
    return rows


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


@demo("Forward passes on small configurations", slow=True, fast={"names": "DeepSpeech,Wav2Letter"})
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


class _Transducer(nn.Module):
    """Wraps an RNNT so that `model(features)` returns joiner logits for one fixed transcript.

    training.fit calls model(x) and loss_fn(output, y); the RNNT also needs the
    transcript as input (the predictor is fed the previous tokens), so the
    wrapper keeps it as a buffer.
    """

    def __init__(self, rnnt: nn.Module, targets: torch.Tensor) -> None:
        super().__init__()
        self.rnnt = rnnt
        self.register_buffer("targets", targets)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        frames = torch.full((features.shape[0],), features.shape[1])
        # The predictor sees "blank, then the tokens so far", so its input is
        # the transcript with a blank in front: U + 1 positions for U tokens.
        history = nn.functional.pad(self.targets, (1, 0), value=BLANK)
        lengths = torch.full((features.shape[0],), history.shape[1])
        logits, _, _, _ = self.rnnt(features, frames, history, lengths)
        return logits


def _rnnt_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    # logits: (batch, frames after time reduction, target length + 1, symbols).
    frames = torch.full((logits.shape[0],), logits.shape[1], dtype=torch.int32)
    lengths = torch.full((logits.shape[0],), targets.shape[1], dtype=torch.int32)
    return F.rnnt_loss(logits, targets.int(), frames, lengths, blank=BLANK)


@demo("RNN-T: train on one utterance, then beam search", slow=True, fast={"steps": 4})
def rnnt_memorise(
    steps: int = 60, lr: float = 0.01, seed: int = 0, writer: Any = None
) -> Iterator[training.Step]:
    """A tiny Emformer RNN-T learns to transcribe one random "utterance".

    The RNN-T loss sums over every alignment of the transcript to the
    frames, so no frame-level labels are needed. The metric decodes with
    RNNTBeamSearch every 20 steps: the transcript appears once the loss is
    low. The blank is the last symbol (7), as RNNTBeamSearch requires.
    """
    g = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        rnnt = M.emformer_rnnt_model(**_RNNT)
    features = torch.randn(1, 20, 40, generator=g)
    targets = torch.tensor([[3, 1, 4, 1, 5, 2, 6]])
    model = _Transducer(rnnt, targets)
    search = M.RNNTBeamSearch(rnnt, blank=BLANK)
    calls = {"n": 0, "last": 0.0}

    def decoded_correct(_logits: torch.Tensor, y: torch.Tensor) -> float:
        # Beam search is expensive: run it every 20 steps and repeat the last value in between.
        calls["n"] += 1
        if calls["n"] % 20 == 0 or calls["n"] == steps:
            was_training = rnnt.training
            rnnt.eval()
            with torch.no_grad():
                best = search(features[0], torch.tensor(features.shape[1]), beam_width=4)[0]
            rnnt.train(was_training)
            tokens = best[0][1:]  # a hypothesis starts with the blank it was seeded with
            calls["last"] = float(tokens == y[0].tolist())
        return calls["last"]

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    data = training.full_batch(features, targets)
    yield from training.fit(
        model,
        _rnnt_loss,
        optimizer,
        data,
        steps=steps,
        metrics={"beam search exact": decoded_correct},
        writer=writer,
    )


@demo("RNN-T pieces: transcribe, predict, join, streaming and the loss", slow=True)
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


def synthetic_emission(
    transcript: str = "HELLO", frames: int = 60, noise: float = 1.0, seed: int = 0
) -> tuple[torch.Tensor, list[str], list[tuple[str, int, int]]]:
    """A CTC log-probability matrix with a known alignment.

    Each character is given a span of frames (with blanks between), its log
    probability is raised there, and noise is added. Returns the emission
    (1, frames, tokens), the token list (blank first) and the true spans.
    """
    g = torch.Generator().manual_seed(seed)
    labels = ["-", *sorted(set(transcript))]
    logits = noise * torch.randn(frames, len(labels), generator=g)
    logits[:, 0] += 2.0  # blanks dominate where nothing is said
    edges = torch.linspace(4, frames - 4, len(transcript) + 1).round().long().tolist()
    truth = []
    for i, ch in enumerate(transcript):
        start, end = edges[i] + 1, edges[i + 1] - 1
        logits[start:end, labels.index(ch)] += 5.0
        truth.append((ch, start, end))
    return logits.log_softmax(-1).unsqueeze(0), labels, truth


@demo("CTC forced alignment")
def forced_alignment(
    transcript: str = "HELLO", noise: float = 1.0, seed: int = 0
) -> dict[str, Any]:
    """Given the emission and the known transcript, find which frames say what.

    forced_align runs the Viterbi algorithm over the CTC graph of the
    transcript: the most likely path that spells exactly these tokens. It
    returns one label per frame (blank or a token) with its log probability.
    merge_tokens turns repeated labels into TokenSpans (token, start, end,
    score), with end exclusive. Repeated letters (LL) need a blank in between,
    which is why CTC cannot merge them by accident.
    """
    emission, labels, truth = synthetic_emission(transcript, noise=noise, seed=seed)
    targets = torch.tensor([[labels.index(ch) for ch in transcript]], dtype=torch.int32)
    aligned, scores = F.forced_align(emission, targets, blank=0)
    # Scores are log probabilities; exp() makes the span score a mean probability.
    spans = F.merge_tokens(aligned[0], scores[0].exp(), blank=0)
    rows = [
        {
            "label": labels[span.token],
            "token": span.token,
            "start": span.start,
            "end": span.end,
            "true start": truth[i][1],
            "true end": truth[i][2],
            "mean probability": round(float(span.score), 3),
            "is a TokenSpan": isinstance(span, F.TokenSpan),
        }
        for i, span in enumerate(spans)
    ]
    return {
        "emission": emission[0],
        "labels": labels,
        "spans": [{"label": r["label"], "start": r["start"], "end": r["end"]} for r in rows],
        "rows": rows,
        "frame labels": "".join(labels[i] for i in aligned[0].tolist()),
    }


@demo("CTC decoders (skipped)")
def ctc_decoders() -> dict[str, Any]:
    """ctc_decoder needs the flashlight-text package; cuda_ctc_decoder needs CUDA.

    Neither is available in this environment (flashlight-text has no wheels
    for Python 3.13), so this demo reports why. forced_align above covers the
    case where the transcript is known.
    """
    try:
        from torchaudio.models.decoder import ctc_decoder

        # A lexicon-free decoder over three tokens is the smallest valid call.
        ctc_decoder(lexicon=None, tokens=["-", "|", "a"])
    except Exception as err:
        cuda = missing("cuda")
        reason = str(err).strip().splitlines()[0]
        raise Unavailable(
            f"ctc_decoder: {reason} cuda_ctc_decoder: {cuda.reason if cuda else 'available'}",
            "Install flashlight-text on Python 3.12 or older; "
            "use a CUDA build for cuda_ctc_decoder.",
        ) from None
    return {"ctc_decoder": "available"}
