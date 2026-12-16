"""torchaudio/03 · Filters, effects and augmentation.

Most audio effects are filters: a biquad is the two-pole, two-zero building
block of equalizers, and reverb is a convolution with a room's impulse
response. Data augmentation for speech models reuses the same tools (noise at
a chosen SNR, speed and pitch changes) plus SpecAugment's masks on the
spectrogram. Every filter here is drawn as a frequency response measured from
its impulse response, and every effect can be heard.

Docs: https://docs.pytorch.org/audio/stable/functional.html#filtering
      https://docs.pytorch.org/audio/stable/transforms.html#augmentations
      https://docs.pytorch.org/audio/stable/tutorials/audio_data_augmentation_tutorial.html
      https://docs.pytorch.org/audio/stable/tutorials/audio_feature_augmentation_tutorial.html
"""

from __future__ import annotations

import math
import time
from typing import Any

import torch

from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

F = optional_import("torchaudio.functional")
T = optional_import("torchaudio.transforms")

_M = "maintenance"
_F = "torchaudio.functional"
_T = "torchaudio.transforms"
_DOCS = "https://docs.pytorch.org/audio/stable"
RATE = 16000

_BIQUADS = (
    "lowpass_biquad highpass_biquad bandpass_biquad bandreject_biquad band_biquad "
    "allpass_biquad equalizer_biquad bass_biquad treble_biquad deemph_biquad riaa_biquad biquad"
)

TOPIC = Topic(
    id="torchaudio/03",
    title="Filters, effects and augmentation",
    summary=(
        "The biquad family with measured frequency responses, lfilter versus filtfilt, "
        "overdrive, phaser, flanger, contrast and dcshift, reverb by convolve and fftconvolve, "
        "add_noise at a chosen SNR, speed, pitch_shift and TimeStretch, SpecAugment masks, "
        "Fade and Vol."
    ),
    requires=("lib:torchaudio",),
    apis=(
        *(Api(f"{_F}.{name}", _M) for name in _BIQUADS.split()),
        Api(f"{_F}.lfilter", _M),
        Api(f"{_F}.filtfilt", _M),
        Api(f"{_F}.overdrive", _M),
        Api(f"{_F}.phaser", _M),
        Api(f"{_F}.flanger", _M),
        Api(f"{_F}.contrast", _M),
        Api(f"{_F}.dcshift", _M),
        Api(f"{_F}.convolve", _M),
        Api(f"{_F}.fftconvolve", _M),
        Api(f"{_F}.add_noise", _M),
        Api(f"{_F}.speed", _M),
        Api(f"{_F}.pitch_shift", _M),
        Api(f"{_F}.phase_vocoder", _M),
        Api(f"{_F}.mask_along_axis", _M),
        Api(f"{_F}.mask_along_axis_iid", _M),
        Api(f"{_T}.Convolve", _M),
        Api(f"{_T}.FFTConvolve", _M),
        Api(f"{_T}.AddNoise", _M),
        Api(f"{_T}.Speed", _M),
        Api(f"{_T}.SpeedPerturbation", _M),
        Api(f"{_T}.PitchShift", _M),
        Api(f"{_T}.PitchShift.initialize_parameters", _M),
        Api(f"{_T}.TimeStretch", _M),
        Api(f"{_T}.TimeMasking", _M),
        Api(f"{_T}.FrequencyMasking", _M),
        Api(f"{_T}.Fade", _M),
        Api(f"{_T}.Vol", _M),
    ),
    docs=(
        f"{_DOCS}/tutorials/audio_data_augmentation_tutorial.html",
        f"{_DOCS}/tutorials/audio_feature_augmentation_tutorial.html",
        "https://www.w3.org/TR/audio-eq-cookbook/",
    ),
)


def music(seconds: float = 2.0, seed: int = 0) -> torch.Tensor:
    """A test signal with something for every effect, shape (1, samples), peak 0.8.

    Plucked notes of an arpeggio (sharp attacks show reverb tails and
    flanging), with harmonics up to a few kHz (filters have something to
    remove) and a little noise.
    """
    g = torch.Generator().manual_seed(seed)
    n = int(seconds * RATE)
    t = torch.arange(n, dtype=torch.float64) / RATE
    wave = torch.zeros(n, dtype=torch.float64)
    notes = (220.0, 277.2, 329.6, 440.0, 329.6, 277.2, 220.0, 164.8)
    step = n // len(notes)
    k = torch.arange(1, 9, dtype=torch.float64).unsqueeze(1)
    for i, f in enumerate(notes):
        local = t[: n - i * step]
        # Harmonics fall off as 1/k; each note decays exponentially (a pluck).
        note = (torch.sin(2 * math.pi * f * k * local) / k).sum(0) * torch.exp(-local * 4)
        wave[i * step :] += note
    wave += 0.01 * torch.randn(n, generator=g, dtype=torch.float64)
    return (0.8 * wave / wave.abs().max()).float().unsqueeze(0)


def response_db(filter_fn, n: int = 8192, amplitude: float = 0.1) -> torch.Tensor:
    """|H(f)| in dB, measured by filtering an impulse and taking its FFT.

    The impulse is 0.1 high, not 1: torchaudio's filters clamp their output
    to [-1, 1] by default, which would cut the peaks of a boosting filter's
    impulse response and distort the measurement.
    """
    impulse = torch.zeros(1, n, dtype=torch.float64)
    impulse[0, 0] = amplitude
    out = filter_fn(impulse)[0] / amplitude
    return 20 * torch.log10(torch.fft.rfft(out).abs().clamp_min(1e-6))


@demo("The biquad family: frequency responses")
def biquads(frequency: float = 1000.0, q: float = 0.707, gain_db: float = 6.0) -> dict[str, Any]:
    """Every *_biquad filter's magnitude response at one centre or cutoff frequency.

    A biquad is y[n] = (b0 x[n] + b1 x[n-1] + b2 x[n-2] - a1 y[n-1] - a2 y[n-2]) / a0;
    the named functions only compute the six coefficients (from the Audio EQ
    Cookbook) and call biquad. Q sets the sharpness, gain the boost or cut of
    shelving and peaking filters. allpass changes phase only, so its
    magnitude is flat. deemph and riaa are fixed curves (CD de-emphasis and
    the vinyl playback curve) defined for 44.1 kHz.
    """
    sr = RATE
    filters = {
        "lowpass_biquad": lambda x: F.lowpass_biquad(x, sr, frequency, q),
        "highpass_biquad": lambda x: F.highpass_biquad(x, sr, frequency, q),
        "bandpass_biquad": lambda x: F.bandpass_biquad(x, sr, frequency, q),
        "bandpass, const_skirt_gain": lambda x: F.bandpass_biquad(
            x, sr, frequency, q, const_skirt_gain=True
        ),
        "bandreject_biquad": lambda x: F.bandreject_biquad(x, sr, frequency, q),
        "band_biquad": lambda x: F.band_biquad(x, sr, frequency, q),
        "allpass_biquad": lambda x: F.allpass_biquad(x, sr, frequency, q),
        "equalizer_biquad": lambda x: F.equalizer_biquad(x, sr, frequency, gain_db, q),
        "bass_biquad (shelf below)": lambda x: F.bass_biquad(x, sr, gain_db, frequency, q),
        "treble_biquad (shelf above)": lambda x: F.treble_biquad(x, sr, gain_db, frequency, q),
    }
    n = 8192
    responses = {name: response_db(fn, n) for name, fn in filters.items()}
    # deemph and riaa only exist for fixed rates (44.1 kHz and up). Measuring
    # them at 44.1 kHz with a longer FFT gives the same 1.95 Hz bin spacing,
    # so their first 4097 bins line up with the 16 kHz axis (0 to 8 kHz).
    n_441 = round(n * 44100 / sr)
    responses["deemph_biquad (44.1 kHz)"] = response_db(lambda x: F.deemph_biquad(x, 44100), n_441)[
        : n // 2 + 1
    ]
    responses["riaa_biquad (44.1 kHz)"] = response_db(lambda x: F.riaa_biquad(x, 44100), n_441)[
        : n // 2 + 1
    ]
    # The same lowpass written out by hand from the cookbook formulas.
    w0 = 2 * math.pi * frequency / sr
    alpha = math.sin(w0) / (2 * q)
    b = ((1 - math.cos(w0)) / 2, 1 - math.cos(w0), (1 - math.cos(w0)) / 2)
    a = (1 + alpha, -2 * math.cos(w0), 1 - alpha)
    by_hand = response_db(lambda x: F.biquad(x, *b, *a), n)
    freqs = torch.fft.rfftfreq(n, 1 / sr)
    nearest = int((freqs - frequency).abs().argmin())
    return {
        "frequencies": freqs,
        "responses": responses,
        "facts": {
            "biquad(cookbook lowpass) == lowpass_biquad": bool(
                torch.allclose(by_hand, responses["lowpass_biquad"], atol=1e-4)
            ),
            f"lowpass gain at {frequency:g} Hz (dB)": round(
                float(responses["lowpass_biquad"][nearest]), 2
            ),
            f"equalizer gain at {frequency:g} Hz (dB)": round(
                float(responses["equalizer_biquad"][nearest]), 2
            ),
            "allpass: largest deviation from 0 dB": round(
                float(responses["allpass_biquad"].abs().max()), 4
            ),
        },
    }


@demo("lfilter and filtfilt: phase, order and clamping")
def lfilter_vs_filtfilt(cutoff: float = 300.0) -> dict[str, Any]:
    """lfilter is causal: it delays what it keeps. filtfilt runs the filter
    forwards and backwards, so the delays cancel (zero phase) and the
    attenuation doubles in dB. Both take the coefficients a (denominator)
    and b (numerator); `clamp=True` (the default) clips the output to [-1, 1].
    """
    t = torch.arange(RATE) / RATE
    slow = torch.sin(2 * math.pi * 50 * t)
    fast = 0.5 * torch.sin(2 * math.pi * 2000 * t)
    wave = (0.6 * (slow + fast)).unsqueeze(0)
    w0 = 2 * math.pi * cutoff / RATE
    alpha = math.sin(w0) / (2 * 0.707)
    b = torch.tensor([(1 - math.cos(w0)) / 2, 1 - math.cos(w0), (1 - math.cos(w0)) / 2])
    a = torch.tensor([1 + alpha, -2 * math.cos(w0), 1 - alpha])
    causal = F.lfilter(wave, a, b)
    zero_phase = F.filtfilt(wave, a, b)
    target = 0.6 * slow

    def lag(x: torch.Tensor) -> int:
        # Delay (in samples) that best lines the output up with the clean 50 Hz part.
        # Search within half a period of 50 Hz (160 samples) to stay unambiguous.
        n = 2 * RATE
        corr = torch.fft.irfft(torch.fft.rfft(x[0], n) * torch.fft.rfft(target, n).conj(), n)
        lags = torch.arange(-150, 151)
        return int(lags[corr[lags % n].argmax()])

    loud = 3 * wave
    # batching=True filters every row with its own coefficient set.
    batch = F.lfilter(
        wave.repeat(2, 1), torch.stack([a, a]), torch.stack([b, b * 0.5]), batching=True
    )
    return {
        "waves": {
            "input": wave[0, :800],
            "lfilter": causal[0, :800],
            "filtfilt": zero_phase[0, :800],
        },
        "facts": {
            "lfilter delay (samples)": lag(causal),
            "filtfilt delay (samples)": lag(zero_phase),
            "lfilter max on 3x input (clamp=True)": float(F.lfilter(loud, a, b).abs().max()),
            "lfilter max on 3x input (clamp=False)": round(
                float(F.lfilter(loud, a, b, clamp=False).abs().max()), 3
            ),
            "batched rows have their own coefficients": bool(
                torch.allclose(batch[1], 0.5 * batch[0], atol=1e-5)
            ),
            "2 kHz left after lfilter (RMS)": round(float(_band_rms(causal, 2000)), 4),
            "2 kHz left after filtfilt (RMS)": round(float(_band_rms(zero_phase, 2000)), 4),
        },
    }


def _band_rms(wave: torch.Tensor, frequency: float) -> float:
    """Amplitude of one frequency (1 s at 16 kHz, so bin index == Hz)."""
    spectrum = torch.fft.rfft(wave[0]).abs() / (wave.shape[-1] / 2)
    return float(spectrum[int(frequency)]) / math.sqrt(2)


@demo("Effects: overdrive, phaser, flanger, contrast, dcshift")
def effects(effect: str = "overdrive", amount: float = 0.5) -> dict[str, Any]:
    """One effect at a time on the plucked arpeggio; `amount` (0 to 1) scales its main knob.

    overdrive clips softly (adds odd harmonics), contrast boosts quiet parts
    with a sine-shaped curve, phaser and flanger mix the signal with a
    delayed copy whose delay is modulated by a low-frequency oscillator,
    dcshift adds a constant offset with an optional limiter.
    """
    wave = music()
    if effect == "overdrive":
        out = F.overdrive(wave, gain=5 + 45 * amount, colour=20)
    elif effect == "phaser":
        out = F.phaser(
            wave,
            RATE,
            gain_in=0.4,
            gain_out=0.74,
            delay_ms=1 + 4 * amount,
            decay=0.4,
            mod_speed=0.5,
        )
    elif effect == "flanger":
        out = F.flanger(wave, RATE, delay=0, depth=1 + 9 * amount, regen=0, width=71, speed=0.5)
    elif effect == "contrast":
        out = F.contrast(wave, enhancement_amount=100 * amount)
    elif effect == "dcshift":
        # With limiter_gain set, peaks that would exceed 1 are limited instead of clipped.
        out = F.dcshift(wave, shift=amount * 0.5, limiter_gain=0.05)
    else:
        raise ValueError(f"unknown effect {effect!r}")
    return {
        "effect": effect,
        "waves": {"input": wave[0], effect: out[0]},
        "spectrograms": {"input": _spec_db(wave), effect: _spec_db(out)},
        "facts": {
            "input peak": round(float(wave.abs().max()), 3),
            "output peak": round(float(out.abs().max()), 3),
            "output mean (DC)": round(float(out.mean()), 4),
            "output shape": tuple(out.shape),
        },
    }


def _spec_db(wave: torch.Tensor, n_fft: int = 512) -> torch.Tensor:
    window = torch.hann_window(n_fft)
    spec = torch.stft(wave[0], n_fft, n_fft // 4, window=window, return_complex=True).abs()
    return 20 * torch.log10(spec.clamp_min(1e-5))


@demo("Reverb by convolution, and noise at a chosen SNR")
def reverb_and_noise(rt60: float = 0.6, snr_db: float = 10.0, seed: int = 0) -> dict[str, Any]:
    """A room is (to first order) a linear filter: convolve with its impulse response.

    The synthetic impulse response is noise decaying by 60 dB in `rt60`
    seconds, like late reverberation. convolve works in the time domain and
    costs O(N * M); fftconvolve multiplies spectra and costs O(N log N), so
    it wins for long responses. add_noise scales the noise to hit the SNR
    exactly; SNR is a tensor so each item of a batch can have its own.
    """
    g = torch.Generator().manual_seed(seed)
    dry = music(1.0)
    length = int(rt60 * RATE)
    t = torch.arange(length) / RATE
    ir = torch.randn(length, generator=g) * torch.exp(-6.91 * t / rt60)  # 6.91 = ln(1000): -60 dB
    ir[0] = 1.0  # the direct sound
    ir = (ir / ir.norm()).unsqueeze(0)
    start = time.perf_counter()
    wet_fft = F.fftconvolve(dry, ir)
    fft_ms = 1000 * (time.perf_counter() - start)
    short = ir[:, :2000]
    start = time.perf_counter()
    direct = F.convolve(dry, short)
    direct_ms = 1000 * (time.perf_counter() - start)
    same = torch.allclose(direct, F.fftconvolve(dry, short), atol=1e-4)
    wet = wet_fft[:, : dry.shape[-1]]
    wet = 0.8 * wet / wet.abs().max()
    noise = torch.randn(1, wet.shape[-1], generator=g)
    noisy = F.add_noise(wet, noise, torch.tensor([snr_db]))
    measured = 10 * torch.log10(wet.pow(2).sum() / (noisy - wet).pow(2).sum())
    noisy_t = T.AddNoise()(wet, noise, torch.tensor([snr_db]))
    return {
        "impulse response": ir[0],
        "waves": {
            "dry": dry[0],
            "reverberant": wet[0],
            f"reverberant + noise at {snr_db:g} dB": noisy[0],
        },
        "facts": {
            "impulse response length": length,
            "fftconvolve output length (N + M - 1)": wet_fft.shape[-1],
            "convolve == fftconvolve (2000-tap response)": bool(same),
            f"fftconvolve with {length} taps (ms)": round(fft_ms, 2),
            "convolve with 2000 taps (ms)": round(direct_ms, 2),
            "mode='same' keeps the input length": tuple(T.FFTConvolve(mode="same")(dry, ir).shape),
            "T.Convolve(mode='valid') length (N - M + 1)": T.Convolve(mode="valid")(
                dry, short
            ).shape[-1],
            "measured SNR (dB)": round(float(measured), 3),
            "AddNoise transform == add_noise": bool(torch.allclose(noisy, noisy_t)),
        },
    }


@demo("Speed, pitch and time stretch", slow=True, fast={"n_steps": 12})
def speed_pitch_stretch(factor: float = 1.25, n_steps: int = 12, seed: int = 0) -> dict[str, Any]:
    """Three changes that sound alike but are not.

    speed resamples: shorter and higher, like a tape played fast. pitch_shift
    changes pitch and keeps the length (time stretch plus resampling).
    TimeStretch changes the length and keeps the pitch, by a phase vocoder on
    the complex spectrogram. SpeedPerturbation picks one factor at random per
    call, which is how speech recipes augment data; it uses torch's global
    generator, so it runs inside fork_rng.

    Cost trap: pitch_shift resamples from int(rate / 2 ** (n_steps / 12)) Hz
    to rate. For an octave (12 steps) that is 8000 to 16000, a cheap 1:2
    ratio; for one semitone it is 15101 to 16000, which share no common
    factor, and the sinc kernel becomes enormous (seconds per call here).
    """
    t = torch.arange(RATE) / RATE
    tone = (0.5 * torch.sin(2 * math.pi * 440 * t)).unsqueeze(0)
    faster, _ = F.speed(tone, RATE, factor)
    faster_t, _ = T.Speed(RATE, factor)(tone)
    shifted = F.pitch_shift(tone, RATE, n_steps)
    shifter = T.PitchShift(RATE, n_steps)
    # PitchShift is a lazy module: its resampling kernel is built on the first call.
    shifter.initialize_parameters(tone)
    shifted_t = shifter(tone)
    n_fft, hop = 512, 128
    spec = torch.stft(tone[0], n_fft, hop, window=torch.hann_window(n_fft), return_complex=True)
    stretched_spec = T.TimeStretch(hop_length=hop, n_freq=n_fft // 2 + 1, fixed_rate=factor)(spec)
    advance = torch.linspace(0, math.pi * hop, n_fft // 2 + 1).unsqueeze(1)
    by_vocoder = F.phase_vocoder(spec, factor, advance)
    stretched = torch.istft(stretched_spec, n_fft, hop, window=torch.hann_window(n_fft))
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        perturb = T.SpeedPerturbation(RATE, [0.9, 1.0, 1.1])
        lengths = [perturb(tone)[0].shape[-1] for _ in range(6)]

    def pitch(x: torch.Tensor) -> float:
        # Strongest frequency, refined by the spectrum's sampling resolution.
        n = x.shape[-1]
        return float(torch.fft.rfftfreq(n, 1 / RATE)[torch.fft.rfft(x.reshape(-1)).abs().argmax()])

    rows = [
        {"method": "input", "seconds": tone.shape[-1] / RATE, "pitch (Hz)": pitch(tone)},
        {
            "method": f"speed x{factor}",
            "seconds": faster.shape[-1] / RATE,
            "pitch (Hz)": pitch(faster),
        },
        {
            "method": f"pitch_shift {n_steps:+d} semitones",
            "seconds": shifted.shape[-1] / RATE,
            "pitch (Hz)": pitch(shifted),
        },
        {
            "method": f"TimeStretch rate {factor}",
            "seconds": stretched.shape[-1] / RATE,
            "pitch (Hz)": pitch(stretched),
        },
    ]
    return {
        "rows": rows,
        "waves": {"speed": faster[0], "pitch_shift": shifted[0], "TimeStretch": stretched},
        "facts": {
            "expected pitch after shift (Hz)": round(440 * 2 ** (n_steps / 12), 1),
            "T.Speed == F.speed": bool(torch.allclose(faster, faster_t)),
            "T.PitchShift == F.pitch_shift": bool(torch.allclose(shifted, shifted_t, atol=1e-5)),
            "phase_vocoder == TimeStretch": bool(
                torch.allclose(by_vocoder, stretched_spec, atol=1e-4)
            ),
            "spectrogram frames before / after stretch": (
                f"{spec.shape[-1]} / {stretched_spec.shape[-1]}"
            ),
            "SpeedPerturbation lengths over 6 calls": lengths,
        },
    }


@demo("SpecAugment masks, Fade and Vol")
def augment(
    time_mask: int = 20,
    freq_mask: int = 12,
    iid: bool = False,
    fade_shape: str = "linear",
    seed: int = 0,
) -> dict[str, Any]:
    """Masks hide random bands of a spectrogram so a model cannot rely on any one.

    TimeMasking and FrequencyMasking draw the band width uniformly up to
    their parameter. On a batch, iid_masks=True draws a different mask per
    example; mask_along_axis_iid does the same in functional form. The masks
    draw from torch's global generator, so they run inside fork_rng. Fade
    ramps the ends with one of five shapes; Vol scales and clips to [-1, 1].
    """
    wave = music(1.0)
    mel = T.MelSpectrogram(RATE, n_fft=512, hop_length=128, n_mels=64)(wave)
    log_mel = torch.log(mel + 1e-6)
    batch = log_mel.repeat(3, 1, 1).unsqueeze(1)  # (batch, channel, mels, time)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        masked_t = T.TimeMasking(time_mask, iid_masks=iid)(batch, mask_value=float(log_mel.min()))
        masked = T.FrequencyMasking(freq_mask, iid_masks=iid)(
            masked_t, mask_value=float(log_mel.min())
        )
        functional = F.mask_along_axis(log_mel, mask_param=freq_mask, mask_value=0.0, axis=1)
        functional_iid = F.mask_along_axis_iid(batch, mask_param=time_mask, mask_value=0.0, axis=3)
    ramp = torch.ones(1, 8000)
    fades = {
        shape: T.Fade(fade_in_len=3000, fade_out_len=3000, fade_shape=shape)(ramp)[0]
        for shape in ("linear", "logarithmic", "exponential", "quarter_sine", "half_sine")
    }
    tone = 0.5 * torch.ones(1, 10)
    return {
        "masked": {f"example {i}": masked[i, 0] for i in range(3)},
        "fades": fades,
        "fade_shape": fade_shape,
        "faded": T.Fade(4000, 4000, fade_shape)(wave)[0],
        "facts": {
            "masked examples identical (iid_masks=False)": bool(
                torch.equal(masked[0], masked[1]) and torch.equal(masked[1], masked[2])
            ),
            "mask_along_axis: masked mel rows": int((functional[0] == 0).all(dim=-1).sum()),
            "mask_along_axis_iid: masked frames per example": [
                int((functional_iid[i, 0] == 0).all(dim=0).sum()) for i in range(3)
            ],
            "Vol(0.5, 'amplitude') on 0.5": float(T.Vol(0.5, "amplitude")(tone).max()),
            "Vol(-6, 'db') on 0.5": round(float(T.Vol(-6.0, "db")(tone).max()), 4),
            "Vol(0.25, 'power') on 0.5": float(T.Vol(0.25, "power")(tone).max()),
            "Vol(4.0) on 0.5 (clipped)": float(T.Vol(4.0)(tone).max()),
        },
    }
