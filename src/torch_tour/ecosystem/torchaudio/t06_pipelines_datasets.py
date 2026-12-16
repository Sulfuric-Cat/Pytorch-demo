"""torchaudio/06 · Pipelines and datasets.

A pipeline bundle packages a pretrained model with everything needed to use
it: the expected sample rate, the label set, feature extraction and the
decoder. Most of that information is available without downloading the
weights, so the catalogue below reads it offline. Two small bundles (the SQUIM
speech-quality estimator, 30 MB, and the ConvTasNet speech separator, 20 MB)
run on synthetic audio behind a download switch. The datasets module wraps
21 public corpora; all are listed with their constructor arguments, and YESNO
(4.7 MB) can be downloaded into data/torchaudio/.

Docs: https://docs.pytorch.org/audio/stable/pipelines.html
      https://docs.pytorch.org/audio/stable/datasets.html
      https://docs.pytorch.org/audio/stable/tutorials/squim_tutorial.html
"""

from __future__ import annotations

import inspect
import math
import re
from pathlib import Path
from typing import Any

import torch

from torch_tour.ecosystem.torchaudio.t02_features import voice
from torch_tour.env import Unavailable, optional_import
from torch_tour.registry import Api, Topic, demo

torchaudio = optional_import("torchaudio")
P = optional_import("torchaudio.pipelines")
D = optional_import("torchaudio.datasets")
F = optional_import("torchaudio.functional")

_M = "maintenance"
_P = "torchaudio.pipelines"
_DOCS = "https://docs.pytorch.org/audio/stable"

BUNDLES = [
    "WAV2VEC2_BASE",
    "WAV2VEC2_LARGE",
    "WAV2VEC2_LARGE_LV60K",
    "WAV2VEC2_XLSR53",
    "WAV2VEC2_XLSR_300M",
    "WAV2VEC2_XLSR_1B",
    "WAV2VEC2_XLSR_2B",
    "HUBERT_BASE",
    "HUBERT_LARGE",
    "HUBERT_XLARGE",
    "WAVLM_BASE",
    "WAVLM_BASE_PLUS",
    "WAVLM_LARGE",
    "WAV2VEC2_ASR_BASE_10M",
    "WAV2VEC2_ASR_BASE_100H",
    "WAV2VEC2_ASR_BASE_960H",
    "WAV2VEC2_ASR_LARGE_10M",
    "WAV2VEC2_ASR_LARGE_100H",
    "WAV2VEC2_ASR_LARGE_960H",
    "WAV2VEC2_ASR_LARGE_LV60K_10M",
    "WAV2VEC2_ASR_LARGE_LV60K_100H",
    "WAV2VEC2_ASR_LARGE_LV60K_960H",
    "VOXPOPULI_ASR_BASE_10K_DE",
    "VOXPOPULI_ASR_BASE_10K_EN",
    "VOXPOPULI_ASR_BASE_10K_ES",
    "VOXPOPULI_ASR_BASE_10K_FR",
    "VOXPOPULI_ASR_BASE_10K_IT",
    "HUBERT_ASR_LARGE",
    "HUBERT_ASR_XLARGE",
    "MMS_FA",
    "EMFORMER_RNNT_BASE_LIBRISPEECH",
    "TACOTRON2_GRIFFINLIM_CHAR_LJSPEECH",
    "TACOTRON2_GRIFFINLIM_PHONE_LJSPEECH",
    "TACOTRON2_WAVERNN_CHAR_LJSPEECH",
    "TACOTRON2_WAVERNN_PHONE_LJSPEECH",
    "CONVTASNET_BASE_LIBRI2MIX",
    "HDEMUCS_HIGH_MUSDB",
    "HDEMUCS_HIGH_MUSDB_PLUS",
    "SQUIM_OBJECTIVE",
    "SQUIM_SUBJECTIVE",
]
DATASETS = [
    "CMUARCTIC",
    "CMUDict",
    "COMMONVOICE",
    "DR_VCTK",
    "FluentSpeechCommands",
    "GTZAN",
    "IEMOCAP",
    "LIBRISPEECH",
    "LIBRITTS",
    "LJSPEECH",
    "LibriLightLimited",
    "LibriMix",
    "MUSDB_HQ",
    "QUESST14",
    "SPEECHCOMMANDS",
    "Snips",
    "TEDLIUM",
    "VCTK_092",
    "VoxCeleb1Identification",
    "VoxCeleb1Verification",
    "YESNO",
]

TOPIC = Topic(
    id="torchaudio/06",
    title="Pipelines and datasets",
    summary=(
        "All 40 pretrained pipeline bundles with their type, sample rate, labels and feature "
        "settings, read without downloading; SQUIM_OBJECTIVE and CONVTASNET_BASE_LIBRI2MIX run "
        "on synthetic audio behind a download switch; the 21 datasets with their constructor "
        "arguments, and YESNO behind a download switch."
    ),
    requires=("lib:torchaudio",),
    apis=(
        *(Api(f"{_P}.{name}", _M) for name in BUNDLES),
        Api(f"{_P}.Wav2Vec2Bundle", _M),
        Api(f"{_P}.Wav2Vec2Bundle.sample_rate", _M),
        Api(f"{_P}.Wav2Vec2ASRBundle", _M),
        Api(f"{_P}.Wav2Vec2ASRBundle.get_labels", _M),
        Api(f"{_P}.Wav2Vec2FABundle", _M),
        Api(f"{_P}.Wav2Vec2FABundle.get_dict", _M),
        Api(f"{_P}.Wav2Vec2FABundle.get_labels", _M),
        Api(f"{_P}.RNNTBundle", _M),
        Api(f"{_P}.RNNTBundle.n_fft", _M),
        Api(f"{_P}.RNNTBundle.n_mels", _M),
        Api(f"{_P}.RNNTBundle.hop_length", _M),
        Api(f"{_P}.RNNTBundle.segment_length", _M),
        Api(f"{_P}.RNNTBundle.right_context_length", _M),
        Api(f"{_P}.Tacotron2TTSBundle", _M),
        Api(f"{_P}.Tacotron2TTSBundle.get_text_processor", _M),
        Api(f"{_P}.Tacotron2TTSBundle.get_vocoder", _M),
        Api(f"{_P}.Tacotron2TTSBundle.TextProcessor.tokens", _M),
        Api(f"{_P}.Tacotron2TTSBundle.Vocoder.sample_rate", _M),
        Api(f"{_P}.SourceSeparationBundle", _M),
        Api(f"{_P}.SourceSeparationBundle.get_model", _M),
        Api(f"{_P}.SourceSeparationBundle.sample_rate", _M),
        Api(f"{_P}.SquimObjectiveBundle", _M),
        Api(f"{_P}.SquimObjectiveBundle.get_model", _M),
        Api(f"{_P}.SquimObjectiveBundle.sample_rate", _M),
        Api(f"{_P}.SquimSubjectiveBundle", _M),
        *(Api(f"torchaudio.datasets.{name}", _M) for name in DATASETS),
    ),
    docs=(
        f"{_DOCS}/pipelines.html",
        f"{_DOCS}/datasets.html",
        f"{_DOCS}/tutorials/squim_tutorial.html",
        f"{_DOCS}/tutorials/hybrid_demucs_tutorial.html",
    ),
)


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


@demo("Every pipeline bundle, without downloading")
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


def _need_download(what: str, size: str) -> None:
    raise Unavailable(
        f"{what} needs its pretrained weights ({size}), which are not downloaded by default.",
        "Switch on 'download' to fetch them into the torch hub cache (TORCH_HOME).",
    )


@demo("SQUIM: speech quality without a reference", slow=True)
def squim(download: bool = False, snr_db: float = 5.0, seed: int = 0) -> dict[str, Any]:
    """SQUIM_OBJECTIVE estimates STOI, PESQ and SI-SDR from the degraded signal alone.

    Those three metrics normally need the clean reference; the model learned
    to predict them without it. Here the reference is known, so the true
    SI-SDR can be put next to the estimate. The synthetic voice is not real
    speech, and it shows: the model rates even the clean signal as badly
    degraded. Its numbers are only meaningful on real speech.
    """
    if not download:
        _need_download("SQUIM_OBJECTIVE", "30 MB")
    bundle = P.SQUIM_OBJECTIVE
    model = bundle.get_model()
    clean = voice(seconds=1.5)
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(seed))
    # add_noise scales the noise to hit the SNR exactly, so the true SI-SDR is known.
    noisy = F.add_noise(clean, noise, torch.tensor([snr_db]))
    rows = []
    with torch.no_grad():
        for label, wave in (("clean", clean), (f"noise at {snr_db:g} dB SNR", noisy)):
            stoi, pesq, si_sdr = model(wave)
            rows.append(
                {
                    "input": label,
                    "STOI estimate (0-1)": round(float(stoi), 3),
                    "PESQ estimate (1-4.5)": round(float(pesq), 2),
                    "SI-SDR estimate (dB)": round(float(si_sdr), 1),
                    "true SI-SDR (dB)": round(_si_sdr(clean, wave), 1),
                }
            )
    return {
        "rows": rows,
        "sample_rate": bundle.sample_rate,
        "waves": {"clean": clean[0], "noisy": noisy[0]},
    }


def _si_sdr(reference: torch.Tensor, estimate: torch.Tensor) -> float:
    """Scale-invariant SDR: project the estimate on the reference, compare the residual."""
    scale = (estimate * reference).sum() / reference.pow(2).sum()
    target = scale * reference
    residual = estimate - target
    if residual.pow(2).sum() == 0:
        return math.inf
    return float(10 * torch.log10(target.pow(2).sum() / residual.pow(2).sum()))


@demo("ConvTasNet: separate two synthetic talkers", slow=True)
def separate(download: bool = False, seed: int = 0) -> dict[str, Any]:
    """CONVTASNET_BASE_LIBRI2MIX splits an 8 kHz mixture of two speakers.

    The talkers here are synthetic voices at different pitches, which the
    model never saw in training, so the separation is imperfect. The
    outputs come in arbitrary order (permutation invariance), so each is
    matched to the source it resembles most.
    """
    if not download:
        _need_download("CONVTASNET_BASE_LIBRI2MIX", "20 MB")
    bundle = P.CONVTASNET_BASE_LIBRI2MIX
    rate = bundle.sample_rate
    model = bundle.get_model()
    low = F.resample(voice(seconds=1.5, seed=seed), 16000, rate)
    # A second "talker": the same voice played 1.5x faster is higher and different in time.
    high, _ = F.speed(voice(seconds=2.25, seed=seed + 1), 16000, 1.5)
    high = F.resample(high, 16000, rate)[:, : low.shape[-1]]
    mixture = low + high
    with torch.no_grad():
        estimates = model(mixture.unsqueeze(0))[0]
    sources = {"lower talker": low[0], "higher talker": high[0]}
    rows = []
    for name, source in sources.items():
        scores = [_si_sdr(source, est) for est in estimates]
        best = max(range(len(scores)), key=scores.__getitem__)
        rows.append(
            {
                "source": name,
                "SI-SDR of the mixture (dB)": round(_si_sdr(source, mixture[0]), 1),
                "SI-SDR of the best output (dB)": round(scores[best], 1),
                "best output index": best,
            }
        )
    return {
        "rows": rows,
        "sample_rate": rate,
        "waves": {"mixture": mixture[0], "output 0": estimates[0], "output 1": estimates[1]},
    }


def _datasets() -> dict[str, type]:
    """Every dataset class, by name."""
    return {
        "CMUARCTIC": D.CMUARCTIC,
        "CMUDict": D.CMUDict,
        "COMMONVOICE": D.COMMONVOICE,
        "DR_VCTK": D.DR_VCTK,
        "FluentSpeechCommands": D.FluentSpeechCommands,
        "GTZAN": D.GTZAN,
        "IEMOCAP": D.IEMOCAP,
        "LIBRISPEECH": D.LIBRISPEECH,
        "LIBRITTS": D.LIBRITTS,
        "LJSPEECH": D.LJSPEECH,
        "LibriLightLimited": D.LibriLightLimited,
        "LibriMix": D.LibriMix,
        "MUSDB_HQ": D.MUSDB_HQ,
        "QUESST14": D.QUESST14,
        "SPEECHCOMMANDS": D.SPEECHCOMMANDS,
        "Snips": D.Snips,
        "TEDLIUM": D.TEDLIUM,
        "VCTK_092": D.VCTK_092,
        "VoxCeleb1Identification": D.VoxCeleb1Identification,
        "VoxCeleb1Verification": D.VoxCeleb1Verification,
        "YESNO": D.YESNO,
    }


@demo("Every dataset class and its arguments")
def dataset_catalog() -> list[dict[str, Any]]:
    """The constructor signature of each dataset, read with inspect (nothing is downloaded).

    Datasets without a `download` argument need the files fetched by hand:
    some require registration or a licence (Common Voice, IEMOCAP), others
    are generated from other corpora with a script (LibriMix).
    """
    rows = []
    for name, cls in _datasets().items():
        params = inspect.signature(cls).parameters
        # First docstring line, without Sphinx citation markup.
        doc = re.sub(r":cite:`[^`]*`|\*", "", (cls.__doc__ or "").strip()).splitlines()
        rows.append(
            {
                "dataset": name,
                "arguments": ", ".join(p for p in params if p != "self"),
                "can download": "download" in params,
                "is a torch Dataset": issubclass(cls, torch.utils.data.Dataset),
                "description": " ".join(doc[0].split()) if doc else "",
            }
        )
    return rows


@demo("YESNO: download and read a tiny dataset", slow=True, requires=("lib:torchcodec", "ffmpeg"))
def yesno(download: bool = False, index: int = 0) -> dict[str, Any]:
    """60 recordings of one man saying eight Hebrew words for "yes" or "no".

    Each item is (waveform, sample_rate, labels), labels being the eight
    yes/no answers encoded in the file name. Files go to data/torchaudio/
    (gitignored). Reading uses torchaudio.load, hence torchcodec.
    """
    root = Path("data") / "torchaudio"
    present = (root / "waves_yesno").is_dir()
    if not download and not present:
        raise Unavailable(
            "YESNO is not downloaded (4.7 MB).",
            "Switch on 'download' to fetch it into data/torchaudio/.",
        )
    root.mkdir(parents=True, exist_ok=True)
    # download=True on an existing copy would fetch the archive again.
    dataset = D.YESNO(root, download=download and not present)
    waveform, sample_rate, labels = dataset[index]
    return {
        "items": len(dataset),
        "waveform": waveform[0],
        "sample_rate": sample_rate,
        "labels": labels,
        "seconds": round(waveform.shape[-1] / sample_rate, 2),
    }
