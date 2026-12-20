"""Every pipeline bundle, without downloading

From torch-tour torchaudio/06, Pipelines and datasets. Runs on its own; needs torchaudio.

Generated from src/torch_tour/ecosystem/torchaudio/t06_pipelines_datasets.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torchaudio.pipelines as P


def _bundles() -> dict[str, Any]:
    """Every bundle object, by name. Building this dict downloads nothing."""
    return {
        "WAV2VEC2_BASE": P.WAV2VEC2_BASE,
        "WAV2VEC2_LARGE": P.WAV2VEC2_LARGE,
        "WAV2VEC2_LARGE_LV60K": P.WAV2VEC2_LARGE_LV60K,
        "WAV2VEC2_XLSR53": P.WAV2VEC2_XLSR53,
        "WAV2VEC2_XLSR_300M": P.WAV2VEC2_XLSR_300M,
        "WAV2VEC2_XLSR_1B": P.WAV2VEC2_XLSR_1B,
        "WAV2VEC2_XLSR_2B": P.WAV2VEC2_XLSR_2B,
        "HUBERT_BASE": P.HUBERT_BASE,
        "HUBERT_LARGE": P.HUBERT_LARGE,
        "HUBERT_XLARGE": P.HUBERT_XLARGE,
        "WAVLM_BASE": P.WAVLM_BASE,
        "WAVLM_BASE_PLUS": P.WAVLM_BASE_PLUS,
        "WAVLM_LARGE": P.WAVLM_LARGE,
        "WAV2VEC2_ASR_BASE_10M": P.WAV2VEC2_ASR_BASE_10M,
        "WAV2VEC2_ASR_BASE_100H": P.WAV2VEC2_ASR_BASE_100H,
        "WAV2VEC2_ASR_BASE_960H": P.WAV2VEC2_ASR_BASE_960H,
        "WAV2VEC2_ASR_LARGE_10M": P.WAV2VEC2_ASR_LARGE_10M,
        "WAV2VEC2_ASR_LARGE_100H": P.WAV2VEC2_ASR_LARGE_100H,
        "WAV2VEC2_ASR_LARGE_960H": P.WAV2VEC2_ASR_LARGE_960H,
        "WAV2VEC2_ASR_LARGE_LV60K_10M": P.WAV2VEC2_ASR_LARGE_LV60K_10M,
        "WAV2VEC2_ASR_LARGE_LV60K_100H": P.WAV2VEC2_ASR_LARGE_LV60K_100H,
        "WAV2VEC2_ASR_LARGE_LV60K_960H": P.WAV2VEC2_ASR_LARGE_LV60K_960H,
        "VOXPOPULI_ASR_BASE_10K_DE": P.VOXPOPULI_ASR_BASE_10K_DE,
        "VOXPOPULI_ASR_BASE_10K_EN": P.VOXPOPULI_ASR_BASE_10K_EN,
        "VOXPOPULI_ASR_BASE_10K_ES": P.VOXPOPULI_ASR_BASE_10K_ES,
        "VOXPOPULI_ASR_BASE_10K_FR": P.VOXPOPULI_ASR_BASE_10K_FR,
        "VOXPOPULI_ASR_BASE_10K_IT": P.VOXPOPULI_ASR_BASE_10K_IT,
        "HUBERT_ASR_LARGE": P.HUBERT_ASR_LARGE,
        "HUBERT_ASR_XLARGE": P.HUBERT_ASR_XLARGE,
        "MMS_FA": P.MMS_FA,
        "EMFORMER_RNNT_BASE_LIBRISPEECH": P.EMFORMER_RNNT_BASE_LIBRISPEECH,
        "TACOTRON2_GRIFFINLIM_CHAR_LJSPEECH": P.TACOTRON2_GRIFFINLIM_CHAR_LJSPEECH,
        "TACOTRON2_GRIFFINLIM_PHONE_LJSPEECH": P.TACOTRON2_GRIFFINLIM_PHONE_LJSPEECH,
        "TACOTRON2_WAVERNN_CHAR_LJSPEECH": P.TACOTRON2_WAVERNN_CHAR_LJSPEECH,
        "TACOTRON2_WAVERNN_PHONE_LJSPEECH": P.TACOTRON2_WAVERNN_PHONE_LJSPEECH,
        "CONVTASNET_BASE_LIBRI2MIX": P.CONVTASNET_BASE_LIBRI2MIX,
        "HDEMUCS_HIGH_MUSDB": P.HDEMUCS_HIGH_MUSDB,
        "HDEMUCS_HIGH_MUSDB_PLUS": P.HDEMUCS_HIGH_MUSDB_PLUS,
        "SQUIM_OBJECTIVE": P.SQUIM_OBJECTIVE,
        "SQUIM_SUBJECTIVE": P.SQUIM_SUBJECTIVE,
    }


def bundle_catalog() -> list[dict[str, Any]]:
    """What each bundle declares about itself, read from the bundle object only.

    Getters that would fetch weights (get_model, get_tacotron2, the phoneme
    text processor, the WaveRNN vocoder, the RNN-T decoder and token
    processor) are not called. The isinstance checks show the six bundle
    families; the Tacotron2 bundles are private subclasses of
    Tacotron2TTSBundle.
    """
    families = (
        (P.Wav2Vec2FABundle, "forced alignment"),
        (P.Wav2Vec2ASRBundle, "speech recognition (CTC)"),
        (P.Wav2Vec2Bundle, "self-supervised encoder"),
        (P.RNNTBundle, "streaming recognition (RNN-T)"),
        (P.Tacotron2TTSBundle, "text to speech"),
        (P.SourceSeparationBundle, "source separation"),
        (P.SquimObjectiveBundle, "quality estimation (no reference)"),
        (P.SquimSubjectiveBundle, "quality estimation (MOS, needs a reference)"),
    )
    rows = []
    for name, bundle in _bundles().items():
        # The first matching family; FA and ASR bundles are also Wav2Vec2Bundles.
        family = next(label for cls, label in families if isinstance(bundle, cls))
        row: dict[str, Any] = {"bundle": name, "class": type(bundle).__name__, "family": family}
        if isinstance(bundle, P.Tacotron2TTSBundle):
            if "CHAR" in name:
                # The character processor is a fixed table; the phoneme one downloads a model.
                processor = bundle.get_text_processor()
                row["labels"] = f"{len(processor.tokens)} characters"
            if "GRIFFINLIM" in name:
                # Griffin-Lim has no weights, so this vocoder needs no download.
                row["sample_rate"] = bundle.get_vocoder().sample_rate
        else:
            row["sample_rate"] = bundle.sample_rate
        if isinstance(bundle, P.Wav2Vec2FABundle):
            row["labels"] = (
                f"{len(bundle.get_labels())} (dictionary: {len(bundle.get_dict())} entries)"
            )
        elif isinstance(bundle, P.Wav2Vec2ASRBundle):
            labels = bundle.get_labels()
            row["labels"] = f"{len(labels)}: {''.join(labels[:12])}..."
        if isinstance(bundle, P.RNNTBundle):
            row["features"] = (
                f"n_fft {bundle.n_fft}, n_mels {bundle.n_mels}, hop {bundle.hop_length}, "
                f"segment {bundle.segment_length}, right context {bundle.right_context_length}"
            )
        rows.append(row)
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(bundle_catalog())
