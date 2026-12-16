"""torchaudio/02 · Spectral features.

Speech and audio models rarely see raw samples: they see time-frequency
features. This topic builds the standard ones from a synthetic voice-like
signal (a gliding harmonic tone with syllables and a noise burst): the
spectrogram, its mel and linear filter-bank versions, the cepstral
coefficients MFCC and LFCC, and their deltas. It also goes back from features
to sound (inverse STFT, Griffin-Lim, inverse mel), measures pitch, centroid,
loudness and voice activity, and checks torchaudio's features against the
Kaldi-compatible implementations.

Docs: https://docs.pytorch.org/audio/stable/functional.html
      https://docs.pytorch.org/audio/stable/transforms.html
      https://docs.pytorch.org/audio/stable/compliance.kaldi.html
      https://docs.pytorch.org/audio/stable/tutorials/audio_feature_extractions_tutorial.html
"""

from __future__ import annotations

import math
from typing import Any

import torch

from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

F = optional_import("torchaudio.functional")
T = optional_import("torchaudio.transforms")
kaldi = optional_import("torchaudio.compliance.kaldi")

_M = "maintenance"
_DOCS = "https://docs.pytorch.org/audio/stable"
_F = "torchaudio.functional"
_T = "torchaudio.transforms"

TOPIC = Topic(
    id="torchaudio/02",
    title="Spectral features",
    summary=(
        "Spectrogram, MelSpectrogram, MFCC and LFCC on a synthetic voice, the mel and linear "
        "filter banks and the DCT drawn, inversion with InverseSpectrogram, GriffinLim and "
        "InverseMelScale, deltas, pitch, spectral centroid, sliding-window CMN, voice "
        "activity, loudness, and the Kaldi-compatible fbank, mfcc and spectrogram."
    ),
    requires=("lib:torchaudio",),
    apis=(
        Api(f"{_F}.spectrogram", _M),
        Api(f"{_F}.inverse_spectrogram", _M),
        Api(f"{_F}.griffinlim", _M),
        Api(f"{_F}.melscale_fbanks", _M),
        Api(f"{_F}.linear_fbanks", _M),
        Api(f"{_F}.create_dct", _M),
        Api(f"{_F}.compute_deltas", _M),
        Api(f"{_F}.detect_pitch_frequency", _M),
        Api(f"{_F}.spectral_centroid", _M),
        Api(f"{_F}.sliding_window_cmn", _M),
        Api(f"{_F}.vad", _M),
        Api(f"{_F}.loudness", _M),
        Api(f"{_T}.Spectrogram", _M),
        Api(f"{_T}.InverseSpectrogram", _M),
        Api(f"{_T}.GriffinLim", _M),
        Api(f"{_T}.MelScale", _M),
        Api(f"{_T}.MelSpectrogram", _M),
        Api(f"{_T}.InverseMelScale", _M),
        Api(f"{_T}.MFCC", _M),
        Api(f"{_T}.LFCC", _M),
        Api(f"{_T}.AmplitudeToDB", _M),
        Api(f"{_T}.ComputeDeltas", _M),
        Api(f"{_T}.SpectralCentroid", _M),
        Api(f"{_T}.SlidingWindowCmn", _M),
        Api(f"{_T}.Vad", _M),
        Api(f"{_T}.Loudness", _M),
        Api("torchaudio.compliance.kaldi.fbank", _M),
        Api("torchaudio.compliance.kaldi.mfcc", _M),
        Api("torchaudio.compliance.kaldi.spectrogram", _M),
    ),
    docs=(
        f"{_DOCS}/tutorials/audio_feature_extractions_tutorial.html",
        f"{_DOCS}/tutorials/audio_feature_augmentation_tutorial.html",
    ),
)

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


@demo("Spectrogram, mel spectrogram, MFCC and LFCC")
def features(
    n_fft: int = 512, hop_length: int = 160, n_mels: int = 64, n_mfcc: int = 20
) -> dict[str, Any]:
    """Four views of the same signal, from detailed to compact.

    The spectrogram has n_fft / 2 + 1 linear frequency bins. The mel
    spectrogram pools them with triangular filters spaced like human pitch
    perception (narrow at low frequencies, wide at high ones). MFCC takes
    the log and a DCT across the mel bands: a few coefficients describe the
    spectral envelope (the "vowel") and drop the harmonic fine structure
    (the "pitch"). LFCC is the same with linearly spaced filters.
    """
    wave = voice()
    to_db = T.AmplitudeToDB(stype="power", top_db=80)
    spec = T.Spectrogram(n_fft=n_fft, hop_length=hop_length)(wave)
    mel = T.MelSpectrogram(sample_rate=RATE, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)(
        wave
    )
    mfcc = T.MFCC(
        sample_rate=RATE,
        n_mfcc=n_mfcc,
        melkwargs={"n_fft": n_fft, "hop_length": hop_length, "n_mels": n_mels},
    )(wave)
    lfcc = T.LFCC(
        sample_rate=RATE,
        n_lfcc=n_mfcc,
        n_filter=n_mels,
        speckwargs={"n_fft": n_fft, "hop_length": hop_length},
    )(wave)
    # MelSpectrogram is exactly Spectrogram followed by MelScale.
    two_step = T.MelScale(n_mels=n_mels, sample_rate=RATE, n_stft=n_fft // 2 + 1)(spec)
    window = torch.hann_window(n_fft)
    functional = F.spectrogram(
        wave,
        pad=0,
        window=window,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        power=2.0,
        normalized=False,
    )
    return {
        "wave": wave[0],
        "images": {
            f"Spectrogram (dB), {spec.shape[-2]} bins": to_db(spec)[0],
            f"MelSpectrogram (dB), {n_mels} mels": to_db(mel)[0],
            f"MFCC, {n_mfcc} coefficients": mfcc[0],
            f"LFCC, {n_mfcc} coefficients": lfcc[0],
        },
        "shapes": {
            "waveform": tuple(wave.shape),
            "Spectrogram": tuple(spec.shape),
            "MelSpectrogram": tuple(mel.shape),
            "MFCC": tuple(mfcc.shape),
            "LFCC": tuple(lfcc.shape),
            "frames = 1 + samples // hop_length (center=True)": 1 + wave.shape[-1] // hop_length,
            "MelSpectrogram == MelScale(Spectrogram)": bool(
                torch.allclose(mel, two_step, rtol=1e-4, atol=1e-6)
            ),
            "functional.spectrogram == transforms.Spectrogram": bool(
                torch.allclose(functional, spec)
            ),
        },
        "seconds": wave.shape[-1] / RATE,
    }


@demo("Filter banks and the DCT")
def filterbanks(n_mels: int = 16, mel_scale: str = "htk", norm: str = "none") -> dict[str, Any]:
    """The matrices behind MelScale, LFCC and MFCC, drawn.

    Each column of a filter bank is one triangular filter over the STFT
    bins. "htk" and "slaney" are two definitions of the mel scale (slaney is
    linear below 1 kHz); norm="slaney" divides each filter by its width so
    wide high filters do not collect more energy than narrow low ones. The
    DCT matrix's rows are cosines: row k measures the k-th "ripple" of the
    log-mel envelope.
    """
    n_freqs = 257
    freqs = torch.linspace(0, RATE / 2, n_freqs)
    mel = F.melscale_fbanks(
        n_freqs,
        0.0,
        RATE / 2,
        n_mels,
        RATE,
        norm=None if norm == "none" else norm,
        mel_scale=mel_scale,
    )
    linear = F.linear_fbanks(n_freqs, 0.0, RATE / 2, n_mels, RATE)
    dct = F.create_dct(n_mfcc=12, n_mels=n_mels, norm="ortho")
    # Where each filter peaks: the spacing grows with frequency on the mel scale.
    centres = freqs[mel.argmax(0)]
    return {
        "freqs": freqs,
        "mel": mel,
        "linear": linear,
        "dct": dct.T,
        "facts": {
            "melscale_fbanks shape (n_freqs, n_mels)": tuple(mel.shape),
            "linear_fbanks shape": tuple(linear.shape),
            "create_dct shape (n_mels, n_mfcc)": tuple(dct.shape),
            "mel filter centres (Hz)": [round(float(c)) for c in centres],
            "DCT (ortho) is orthonormal": bool(
                torch.allclose(dct.T @ dct, torch.eye(12), atol=1e-5)
            ),
        },
    }


@demo("Back to sound: inverse STFT, Griffin-Lim, inverse mel", slow=True, fast={"n_iter": 4})
def inversion(n_iter: int = 16, momentum: float = 0.99, seed: int = 0) -> dict[str, Any]:
    """Three ways back to a waveform, from most to least information.

    The complex STFT keeps the phase, so InverseSpectrogram is exact. A power
    spectrogram has lost the phase; Griffin-Lim estimates one by iterating
    STFT and inverse STFT (momentum speeds it up). A mel spectrogram has also
    lost frequency detail; InverseMelScale solves a least-squares problem to
    get a linear spectrogram back first. GriffinLim starts from random phase
    drawn from torch's global generator, so it runs inside fork_rng.
    """
    wave = voice()
    n_fft, hop = 512, 128
    complex_spec = T.Spectrogram(n_fft=n_fft, hop_length=hop, power=None)(wave)
    exact = T.InverseSpectrogram(n_fft=n_fft, hop_length=hop)(complex_spec, length=wave.shape[-1])
    window = torch.hann_window(n_fft)
    exact_f = F.inverse_spectrogram(
        complex_spec, wave.shape[-1], 0, window, n_fft, hop, n_fft, normalized=False
    )
    power = complex_spec.abs() ** 2
    mel = T.MelScale(n_mels=80, sample_rate=RATE, n_stft=n_fft // 2 + 1)(power)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        griffin = T.GriffinLim(
            n_fft=n_fft, hop_length=hop, n_iter=n_iter, momentum=momentum, length=wave.shape[-1]
        )
        from_power = griffin(power)
        # At this n_fft the lowest mel filters are narrower than an STFT bin and
        # overlap on the same few bins, so the filter matrix is rank deficient:
        # "gelsd" (SVD based) copes with that, the default "gels" fails.
        linear_again = T.InverseMelScale(
            n_stft=n_fft // 2 + 1, n_mels=80, sample_rate=RATE, driver="gelsd"
        )(mel)
        from_mel = griffin(linear_again)
        functional_gl = F.griffinlim(
            power, window, n_fft, hop, n_fft, 2.0, n_iter, momentum, wave.shape[-1], rand_init=False
        )

    def convergence(estimate: torch.Tensor) -> float:
        # Spectral convergence: how far the magnitude of the result is from the target, in dB.
        mag = T.Spectrogram(n_fft=n_fft, hop_length=hop, power=1.0)(estimate)
        target = complex_spec.abs()
        return round(float(20 * torch.log10((mag - target).norm() / target.norm())), 1)

    return {
        "waves": {
            "original": wave[0],
            "InverseSpectrogram (has phase)": exact[0],
            f"GriffinLim, {n_iter} iterations": from_power[0],
            "InverseMelScale + GriffinLim": from_mel[0],
        },
        "facts": {
            "InverseSpectrogram max error": float((exact - wave).abs().max()),
            "functional.inverse_spectrogram equal": bool(torch.allclose(exact, exact_f, atol=1e-6)),
            "spectral convergence (dB), GriffinLim": convergence(from_power),
            "spectral convergence (dB), inverse mel + GriffinLim": convergence(from_mel),
            "spectral convergence (dB), functional griffinlim, zero initial phase": convergence(
                functional_gl
            ),
            "sample-wise error of GriffinLim (phase differs)": round(
                float((from_power - wave).abs().mean()), 3
            ),
        },
    }


@demo("Pitch, centroid, deltas and normalisation")
def descriptors() -> dict[str, Any]:
    """Per-frame measurements on the voice signal.

    detect_pitch_frequency uses normalised cross-correlation (autocorrelation)
    and a median filter; it reports a value for every frame, including
    silent ones, so read it where the syllables are; even there it sometimes
    reports half the true pitch (an octave error, the classic failure of
    autocorrelation trackers). The spectral centroid is
    the "centre of mass" of the spectrum: it jumps up in the noise burst.
    compute_deltas estimates the time derivative of each feature row;
    sliding_window_cmn subtracts a running mean per coefficient.
    """
    wave = voice()
    pitch = F.detect_pitch_frequency(
        wave, RATE, frame_time=0.02, win_length=5, freq_low=80, freq_high=400
    )
    n_fft, hop = 512, 160
    window = torch.hann_window(n_fft)
    centroid = F.spectral_centroid(wave, RATE, 0, window, n_fft, hop, n_fft)
    centroid_t = T.SpectralCentroid(RATE, n_fft=n_fft, hop_length=hop)(wave)
    mfcc = T.MFCC(
        sample_rate=RATE, n_mfcc=13, melkwargs={"n_fft": n_fft, "hop_length": hop, "n_mels": 40}
    )(wave)
    deltas = F.compute_deltas(mfcc, win_length=5)
    delta_deltas = T.ComputeDeltas(win_length=5)(deltas)
    # CMN works on (..., time, feature): transpose the MFCC (feature, time) first.
    cmn = F.sliding_window_cmn(mfcc.transpose(-1, -2), cmn_window=100, center=True)
    cmn_t = T.SlidingWindowCmn(cmn_window=100, center=True)(mfcc.transpose(-1, -2))
    pitch_t = torch.arange(pitch.shape[-1]) * (wave.shape[-1] / RATE) / pitch.shape[-1]
    true_f0 = 120 + 100 * pitch_t / 1.5
    voiced = ((pitch_t > 0.2) & (pitch_t < 0.4)) | ((pitch_t > 1.1) & (pitch_t < 1.3))
    return {
        "pitch time": pitch_t,
        "pitch": pitch[0],
        "true f0": true_f0,
        "centroid": centroid[0],
        "images": {
            "MFCC": mfcc[0],
            "delta (compute_deltas)": deltas[0],
            "delta-delta (ComputeDeltas)": delta_deltas[0],
            "after sliding_window_cmn": cmn[0].T,
        },
        "facts": {
            "pitch frames": pitch.shape[-1],
            "median |pitch - true f0| in voiced frames (Hz)": round(
                float((pitch[0][voiced] - true_f0[voiced]).abs().median()), 1
            ),
            "SpectralCentroid == spectral_centroid": bool(
                torch.allclose(centroid, centroid_t, equal_nan=True)
            ),
            "SlidingWindowCmn == sliding_window_cmn": bool(torch.allclose(cmn, cmn_t)),
            "mean per coefficient before CMN (first 3)": [
                round(float(v), 1) for v in mfcc[0, :3].mean(-1)
            ],
            "mean per coefficient after CMN (first 3)": [
                round(float(v), 2) for v in cmn[0, :, :3].mean(0)
            ],
        },
    }


@demo("Voice activity and loudness")
def activity_and_loudness(gain_db: float = -6.0, lead_seconds: float = 0.5) -> dict[str, Any]:
    """vad trims silence (and low noise) from the start of a recording;
    loudness measures perceived level in LUFS (ITU-R BS.1770).

    vad only trims the front. To trim both ends, the documented trick is to
    reverse, trim, and reverse again. Loudness follows the gain exactly
    (-6 dB gain gives about -6 LU) as long as the signal stays within [-1, 1]:
    the K-weighting filters inside clamp their output there. Unlike a plain
    RMS, loudness weights frequencies by how loud they sound and gates out
    silence.
    """
    g = torch.Generator().manual_seed(0)
    speech = voice()[:, int(0.1 * RATE) :]
    # Faint noise rather than digital zeros, as in a real recording.
    lead = 0.002 * torch.randn(1, int(lead_seconds * RATE), generator=g)
    padded = torch.cat([lead, speech, lead], dim=-1)
    front = F.vad(padded, RATE)
    # Reverse, trim the (new) front, reverse back: trims the end too.
    both = F.vad(T.Vad(RATE)(padded).flip(-1), RATE).flip(-1)
    level = float(F.loudness(padded, RATE))
    quieter = float(T.Loudness(RATE)(F.gain(padded, gain_db)))
    return {
        "waves": {
            "input": padded[0],
            "vad (front trimmed)": front[0],
            "trimmed at both ends": both[0],
        },
        "facts": {
            "input seconds": round(padded.shape[-1] / RATE, 3),
            "after vad (s)": round(front.shape[-1] / RATE, 3),
            "after reverse-vad-reverse (s)": round(both.shape[-1] / RATE, 3),
            "loudness (LUFS)": round(level, 2),
            f"loudness after {gain_db} dB gain": round(quieter, 2),
            "difference (LU)": round(quieter - level, 2),
        },
    }


@demo("Kaldi-compatible features against torchaudio's own")
def kaldi_compat(num_mel_bins: int = 40) -> dict[str, Any]:
    """compliance.kaldi reproduces Kaldi's compute-fbank-feats and friends.

    Kaldi's defaults differ from torchaudio's: 25 ms frames every 10 ms with
    snip_edges (no padding, so fewer frames), a "povey" window, DC removal,
    pre-emphasis 0.97, log of a floored energy, and (time, feature) output
    instead of (feature, time). The two log-mel features still carry the same
    information, which the correlation shows.
    """
    wave = voice()
    # Kaldi works on int16-scale samples; the scale only shifts log features.
    scaled = wave * 32768
    fbank = kaldi.fbank(scaled, num_mel_bins=num_mel_bins, sample_frequency=RATE)
    mfcc = kaldi.mfcc(scaled, num_mel_bins=num_mel_bins, sample_frequency=RATE)
    spec = kaldi.spectrogram(scaled, sample_frequency=RATE)
    mel = T.MelSpectrogram(
        sample_rate=RATE,
        n_fft=512,
        win_length=400,
        hop_length=160,
        n_mels=num_mel_bins,
        f_min=20.0,
        center=False,
    )(scaled)
    log_mel = torch.log(mel.clamp_min(1e-6))[0].T  # (time, mels) like Kaldi
    frames = min(log_mel.shape[0], fbank.shape[0])
    a = fbank[:frames].flatten() - fbank[:frames].mean()
    b = log_mel[:frames].flatten() - log_mel[:frames].mean()
    corr = float((a * b).sum() / (a.norm() * b.norm()))
    return {
        "images": {"kaldi.fbank (log mel)": fbank.T, "log MelSpectrogram (torchaudio)": log_mel.T},
        "facts": {
            "kaldi.fbank shape (frames, mels)": tuple(fbank.shape),
            "kaldi.mfcc shape (frames, ceps)": tuple(mfcc.shape),
            "kaldi.spectrogram shape (frames, bins)": tuple(spec.shape),
            "MelSpectrogram shape (mels, frames)": tuple(mel.shape[-2:]),
            "frames by Kaldi's formula 1 + (N - 400) // 160": 1 + (wave.shape[-1] - 400) // 160,
            "correlation of the two log-mel features": round(corr, 3),
        },
    }
