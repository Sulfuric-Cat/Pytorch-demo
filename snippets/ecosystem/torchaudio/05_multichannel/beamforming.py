"""MVDR beamforming: every variant, scored by SNR gain

From torch-tour torchaudio/05, Multi-channel processing and metrics. Runs on its own; needs torch, torchaudio.

Generated from src/torch_tour/ecosystem/torchaudio/t05_multichannel.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torchaudio.functional as F
import torchaudio.transforms as T

RATE = 16000


def voice(seconds: float = 1.5, sample_rate: int = RATE, seed: int = 0) -> torch.Tensor:
    """A voice-like test signal, shape (1, samples).

    A harmonic tone whose pitch glides from 120 to 220 Hz (like intonation),
    shaped by two resonances (like vowel formants), switched on and off in
    three "syllables", with a short noise burst (like a fricative) and
    silence at both ends.
    """
    g = torch.Generator().manual_seed(seed)
    n = int(seconds * sample_rate)
    t = torch.arange(n, dtype=torch.float64) / sample_rate
    f0 = 120 + 100 * t / seconds
    phase = 2 * math.pi * torch.cumsum(f0, 0) / sample_rate
    # All harmonics at once, as a (harmonics, samples) matrix: one big op is
    # much faster than a Python loop of small ones.
    k = torch.arange(1, 30, dtype=torch.float64).unsqueeze(1)
    freq = k * f0
    # Formant-like weighting: peaks near 700 Hz and 1800 Hz.
    weight = torch.exp(-(((freq - 700) / 250) ** 2)) + 0.6 * torch.exp(
        -(((freq - 1800) / 300) ** 2)
    )
    tone = ((weight + 0.02) * torch.sin(k * phase) * (freq < sample_rate / 2)).sum(0)
    envelope = torch.zeros(n, dtype=torch.float64)
    for start, stop in ((0.15, 0.45), (0.55, 0.8), (1.05, 1.35)):
        a, b = int(start * sample_rate), int(stop * sample_rate)
        # A shorter clip simply cuts off the later syllables.
        window = torch.hann_window(b - a, periodic=False, dtype=torch.float64)
        envelope[a:b] = window[: max(0, min(b, n) - a)]
    burst = torch.zeros(n, dtype=torch.float64)
    a, b = min(int(0.85 * sample_rate), n), min(int(0.98 * sample_rate), n)
    burst[a:b] = 0.05 * torch.randn(b - a, generator=g, dtype=torch.float64)
    burst = burst - burst.roll(1)  # a crude high-pass: fricatives are mostly high frequencies
    wave = tone * envelope / tone.abs().max() * 0.8 + burst
    # Peak at 0.9: several torchaudio filters clamp their output to [-1, 1].
    wave = 0.9 * wave / wave.abs().max()
    return wave.float().unsqueeze(0)


N_FFT, HOP = 512, 128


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(beamforming())
