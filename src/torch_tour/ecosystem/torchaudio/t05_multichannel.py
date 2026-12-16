"""torchaudio/05 · Multi-channel processing and metrics.

With two or more microphones, sound from different directions reaches them
with different delays. A beamformer combines the channels with complex
weights per frequency so that the target direction passes unchanged and
everything else is attenuated. MVDR (minimum variance distortionless
response) chooses the weights that minimise output power under that
constraint, using the spatial covariance (PSD) matrices of speech and noise.
The demos build a synthetic two-microphone recording, compute the PSDs from
masks, and compare every MVDR variant torchaudio offers by the SNR gain they
achieve. Two metrics close the topic: edit distance (the core of word error
rate) and the Fréchet distance (the core of FAD and FID).

Docs: https://docs.pytorch.org/audio/stable/functional.html#multi-channel
      https://docs.pytorch.org/audio/stable/transforms.html#multi-channel
      https://docs.pytorch.org/audio/stable/tutorials/mvdr_tutorial.html
"""

from __future__ import annotations

import math
from typing import Any

import torch

from torch_tour.ecosystem.torchaudio.t02_features import voice
from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

F = optional_import("torchaudio.functional")
T = optional_import("torchaudio.transforms")

_M = "maintenance"
_F = "torchaudio.functional"
_T = "torchaudio.transforms"
_DOCS = "https://docs.pytorch.org/audio/stable"
RATE = 16000
N_FFT, HOP = 512, 128

TOPIC = Topic(
    id="torchaudio/05",
    title="Multi-channel processing and metrics",
    summary=(
        "A synthetic two-microphone recording with a talker and an interferer: PSD matrices "
        "from masks, MVDR beamforming in every form (MVDR with three solutions, SoudenMVDR, "
        "RTFMVDR, and the functional mvdr_weights_*, rtf_evd, rtf_power, apply_beamforming) "
        "compared by SNR gain; then edit_distance and frechet_distance."
    ),
    requires=("lib:torchaudio",),
    apis=(
        Api(f"{_F}.psd", _M),
        Api(f"{_F}.mvdr_weights_souden", _M),
        Api(f"{_F}.mvdr_weights_rtf", _M),
        Api(f"{_F}.rtf_evd", _M),
        Api(f"{_F}.rtf_power", _M),
        Api(f"{_F}.apply_beamforming", _M),
        Api(f"{_T}.PSD", _M),
        Api(f"{_T}.MVDR", _M),
        Api(f"{_T}.SoudenMVDR", _M),
        Api(f"{_T}.RTFMVDR", _M),
        Api(f"{_F}.edit_distance", _M),
        Api(f"{_F}.frechet_distance", _M),
    ),
    docs=(f"{_DOCS}/tutorials/mvdr_tutorial.html",),
)


def _delay(wave: torch.Tensor, samples: float) -> torch.Tensor:
    """Delay a 1-D signal by a (possibly fractional) number of samples.

    A delay is a phase shift that grows with frequency, so it is applied
    exactly in the frequency domain; padding avoids wrap-around.
    """
    n = wave.shape[-1]
    size = 2 * n
    spectrum = torch.fft.rfft(wave.double(), size)
    freqs = torch.fft.rfftfreq(size)
    shifted = torch.fft.irfft(spectrum * torch.exp(-2j * math.pi * freqs * samples), size)
    return shifted[:n].float()


def recording(
    interferer_db: float = 0.0, diffuse_db: float = -25.0, seed: int = 0, seconds: float = 1.5
) -> dict[str, torch.Tensor]:
    """Two microphones 5 cm apart; a talker at broadside, an interferer from the side.

    The talker reaches both microphones at the same time (delay 0). The
    interferer, a noise source with a hum, arrives 2.3 samples later at
    microphone 1 (about 5 cm at 343 m/s and 16 kHz). Independent "diffuse"
    noise is added to each microphone. Returns the clean and noise images
    per microphone, shape (2, samples) each, so SNRs can be measured exactly.
    """
    g = torch.Generator().manual_seed(seed)
    speech = voice(seconds=seconds, seed=seed)[0]
    n = speech.shape[-1]
    t = torch.arange(n) / RATE
    source = torch.randn(n, generator=g) + 2 * torch.sin(2 * math.pi * 300 * t)
    source = source / source.pow(2).mean().sqrt() * speech.pow(2).mean().sqrt()
    source = source * 10 ** (interferer_db / 20)
    clean = torch.stack([speech, speech])
    interferer = torch.stack([source, _delay(source, 2.3)])
    diffuse = torch.randn(2, n, generator=g) * speech.pow(2).mean().sqrt() * 10 ** (diffuse_db / 20)
    return {"clean": clean, "noise": interferer + diffuse}


def _stft(x: torch.Tensor) -> torch.Tensor:
    window = torch.hann_window(N_FFT)
    return torch.stft(x, N_FFT, HOP, window=window, return_complex=True)


def _istft(spec: torch.Tensor, length: int) -> torch.Tensor:
    return torch.istft(spec, N_FFT, HOP, window=torch.hann_window(N_FFT), length=length)


def _snr(clean: torch.Tensor, noise: torch.Tensor) -> float:
    return float(10 * torch.log10(clean.pow(2).sum() / noise.pow(2).sum()))


@demo("MVDR beamforming: every variant, scored by SNR gain", slow=True, fast={"seconds": 0.6})
def beamforming(
    interferer_db: float = 0.0,
    diffuse_db: float = -25.0,
    mask_floor: float = 0.0,
    seconds: float = 1.5,
) -> dict[str, Any]:
    """Estimate PSD matrices from masks, compute MVDR weights six ways, compare.

    The masks are "oracle" ratio masks built from the known clean and noise
    signals (in practice a neural network predicts them). A beamformer is
    linear, so applying the weights to the clean and noise parts separately
    gives the exact output SNR. Reference channel 0 is the one the output
    should match. `mask_floor` blurs the masks, as an imperfect estimator would.
    """
    rec = recording(interferer_db, diffuse_db, seconds=seconds)
    clean, noise = _stft(rec["clean"]), _stft(rec["noise"])
    mixture = clean + noise
    # Ratio masks per time-frequency bin, shared by both channels.
    s_power, n_power = clean.abs().pow(2).mean(0), noise.abs().pow(2).mean(0)
    mask_s = (s_power / (s_power + n_power)).clamp(mask_floor, 1 - mask_floor)
    mask_n = 1 - mask_s
    # psd wants (..., channel, freq, time) and returns (..., freq, channel, channel).
    psd_s = F.psd(mixture, mask_s)
    psd_n = F.psd(mixture, mask_n)
    psd_s_t = T.PSD()(mixture, mask_s)
    ref = 0
    weights = {
        "mvdr_weights_souden": F.mvdr_weights_souden(psd_s, psd_n, ref),
        "mvdr_weights_rtf + rtf_evd": F.mvdr_weights_rtf(F.rtf_evd(psd_s), psd_n, ref),
        "mvdr_weights_rtf + rtf_power": F.mvdr_weights_rtf(
            F.rtf_power(psd_s, psd_n, ref), psd_n, ref
        ),
    }
    rows = []
    length = rec["clean"].shape[-1]
    outputs = {}
    for name, w in weights.items():
        out_s = F.apply_beamforming(w, clean)
        out_n = F.apply_beamforming(w, noise)
        outputs[name] = _istft(out_s + out_n, length)
        rows.append(
            {"method": name, "output SNR (dB)": _snr(_istft(out_s, length), _istft(out_n, length))}
        )
    # The module forms compute the weights and apply them to the mixture in
    # one call, so their output cannot be split into parts; they are scored
    # against the clean reference instead (see _snr_of_module).
    for solution in ("ref_channel", "stv_evd", "stv_power"):
        mvdr = T.MVDR(ref_channel=ref, solution=solution)
        enhanced = mvdr(mixture, mask_s, mask_n)
        outputs[f"MVDR(solution={solution!r})"] = _istft(enhanced, length)
        rows.append(
            {
                "method": f"MVDR(solution={solution!r})",
                "output SNR (dB)": _snr_of_module(enhanced, clean[ref], length),
            }
        )
    souden = T.SoudenMVDR()(mixture, psd_s, psd_n, reference_channel=ref)
    rtf = T.RTFMVDR()(mixture, F.rtf_evd(psd_s), psd_n, reference_channel=ref)
    rows.append(
        {"method": "SoudenMVDR", "output SNR (dB)": _snr_of_module(souden, clean[ref], length)}
    )
    rows.append(
        {"method": "RTFMVDR (rtf_evd)", "output SNR (dB)": _snr_of_module(rtf, clean[ref], length)}
    )
    input_snr = _snr(rec["clean"][ref], rec["noise"][ref])
    for row in rows:
        row["output SNR (dB)"] = round(row["output SNR (dB)"], 2)
        row["gain over mic 0 (dB)"] = round(row["output SNR (dB)"] - input_snr, 2)
    return {
        "rows": rows,
        "input SNR at mic 0 (dB)": round(input_snr, 2),
        "waves": {
            "mic 0 (talker + interferer)": rec["clean"][0] + rec["noise"][0],
            "after mvdr_weights_souden": outputs["mvdr_weights_souden"],
            "clean talker": rec["clean"][0],
        },
        "masks": {"speech mask": mask_s, "noise mask": mask_n},
        "facts": {
            "PSD matrix shape (freq, channel, channel)": tuple(psd_s.shape),
            "PSD transform == functional psd": bool(torch.allclose(psd_s, psd_s_t, atol=1e-5)),
            "PSD matrices are Hermitian": bool(
                torch.allclose(psd_s, psd_s.transpose(-1, -2).conj(), atol=1e-5)
            ),
            "weights shape (freq, channel)": tuple(weights["mvdr_weights_souden"].shape),
        },
    }


def _snr_of_module(enhanced: torch.Tensor, clean_ref: torch.Tensor, length: int) -> float:
    """SNR of an enhanced spectrogram, treating everything but the clean reference as noise.

    The MVDR modules return only the mixture output, so the noise is
    estimated as the difference to the clean reference channel. With the
    distortionless constraint the speech part is (nearly) unchanged, so this
    matches the exact split used for the functional forms.
    """
    out = _istft(enhanced, length)
    target = _istft(clean_ref, length)
    return _snr(target, out - target)


@demo("Edit distance and word error rate")
def edit_distances(
    reference: str = "the cat sat on the mat", hypothesis: str = "the cat sit on mat"
) -> dict[str, Any]:
    """edit_distance counts insertions, deletions and substitutions (Levenshtein).

    It works on any sequences: strings give character edits, lists of words
    give word edits. Word error rate is the word edit distance divided by
    the number of reference words, which is why it can exceed 100 %.
    """
    ref_words, hyp_words = reference.split(), hypothesis.split()
    words = F.edit_distance(ref_words, hyp_words)
    chars = F.edit_distance(reference, hypothesis)
    return {
        "word edits": words,
        "character edits": chars,
        "WER": round(words / max(len(ref_words), 1), 3),
        "CER": round(chars / max(len(reference), 1), 3),
        "edit_distance('kitten', 'sitting')": F.edit_distance("kitten", "sitting"),
        "edit_distance([1, 2, 3], [1, 3])": F.edit_distance([1, 2, 3], [1, 3]),
        # Every extra word is an insertion, so WER has no upper bound.
        "WER for reference 'yes', hypothesis 'no no no'": F.edit_distance(
            ["yes"], ["no", "no", "no"]
        ),
    }


@demo("Fréchet distance between Gaussians")
def frechet(
    shift: float = 1.0, scale: float = 1.0, dim: int = 8, samples: int = 2000, seed: int = 0
) -> dict[str, Any]:
    """The distance behind FAD (audio) and FID (images): fit a Gaussian to each
    set of embeddings and compare means and covariances.

    Two samples from the same distribution give a small positive value, not
    zero, because the means and covariances are estimated from finite data.
    The data is float64 because the matrix square root inside is sensitive
    to rounding.
    """
    g = torch.Generator().manual_seed(seed)
    real = torch.randn(samples, dim, generator=g, dtype=torch.float64)
    same = torch.randn(samples, dim, generator=g, dtype=torch.float64)
    fake = torch.randn(samples, dim, generator=g, dtype=torch.float64) * scale + shift

    def stats(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return x.mean(0), torch.cov(x.T)

    mu_r, sigma_r = stats(real)
    curve_shifts = torch.linspace(0, 2, 9)
    curve = [float(F.frechet_distance(mu_r, sigma_r, *stats(same + s))) for s in curve_shifts]
    return {
        "same distribution": round(float(F.frechet_distance(mu_r, sigma_r, *stats(same))), 4),
        f"shifted by {shift}, scaled by {scale}": round(
            float(F.frechet_distance(mu_r, sigma_r, *stats(fake))), 4
        ),
        # For identity covariances the formula gives |shift|^2 * dim + dim * (scale - 1)^2.
        "closed form for these Gaussians": round(dim * shift**2 + dim * (scale - 1) ** 2, 4),
        "curve shifts": curve_shifts,
        "curve": curve,
    }
