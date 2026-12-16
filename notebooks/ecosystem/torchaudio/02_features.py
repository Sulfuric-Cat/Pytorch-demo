import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="torchaudio/02 · Spectral features")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchaudio import t02_features as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    ft_nfft = mo.ui.dropdown({"256": 256, "512": 512, "1024": 1024}, value="512", label="n_fft")
    ft_hop = mo.ui.slider(40, 400, value=160, step=20, label="hop_length", show_value=True)
    ft_mels = mo.ui.slider(16, 128, value=64, step=8, label="n_mels", show_value=True)
    ft_mfcc = mo.ui.slider(4, 40, value=20, step=1, label="n_mfcc / n_lfcc", show_value=True)
    mo.hstack([ft_nfft, ft_hop, ft_mels, ft_mfcc], justify="start", gap=2, wrap=True)
    return ft_hop, ft_mels, ft_mfcc, ft_nfft


@app.cell
def _(Unavailable, ft_hop, ft_mels, ft_mfcc, ft_nfft, gui, mo, topic, viz):
    _f = gui.run(
        topic.features,
        n_fft=ft_nfft.value,
        hop_length=ft_hop.value,
        n_mels=ft_mels.value,
        n_mfcc=min(ft_mfcc.value, ft_mels.value),
    )
    gui.demo(
        topic.features,
        _f
        if isinstance(_f, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.eco_media.waveforms({"synthetic voice": _f["wave"]}, topic.RATE)),
                mo.audio(_f["wave"].numpy(), rate=topic.RATE),
                gui.figure(
                    viz.eco_media.spectrograms(
                        _f["images"], columns=2, shared_scale=False, cmap="magma"
                    )
                ),
                gui.facts(_f["shapes"]),
            ]
        ),
        note="Three syllables with rising pitch, a noise burst at 0.9 s. In the spectrogram you see harmonics; MFCC keeps only the envelope.",
    )


@app.cell
def _(mo):
    fb_mels = mo.ui.slider(4, 64, value=16, label="n_mels", show_value=True)
    fb_scale = mo.ui.dropdown(["htk", "slaney"], value="htk", label="mel_scale")
    fb_norm = mo.ui.dropdown(["none", "slaney"], value="none", label="norm")
    mo.hstack([fb_mels, fb_scale, fb_norm], justify="start", gap=2)
    return fb_mels, fb_norm, fb_scale


@app.cell
def _(Unavailable, fb_mels, fb_norm, fb_scale, gui, mo, topic, viz):
    _b = gui.run(
        topic.filterbanks, n_mels=fb_mels.value, mel_scale=fb_scale.value, norm=fb_norm.value
    )
    gui.demo(
        topic.filterbanks,
        _b
        if isinstance(_b, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_media.filterbank(_b["mel"], _b["freqs"], title="melscale_fbanks")
                ),
                gui.figure(
                    viz.eco_media.filterbank(_b["linear"], _b["freqs"], title="linear_fbanks")
                ),
                mo.hstack(
                    [
                        gui.figure(
                            viz.tensor_heatmap(
                                _b["dct"], title="create_dct (rows: coefficients)", cmap="RdBu_r"
                            )
                        ),
                        gui.facts(_b["facts"]),
                    ],
                    align="start",
                ),
            ]
        ),
    )


@app.cell
def _(gui, mo):
    inv_iter = mo.ui.slider(1, 64, value=16, label="n_iter", show_value=True)
    inv_momentum = mo.ui.slider(0.0, 0.99, value=0.99, step=0.01, label="momentum", show_value=True)
    inv_button = gui.run_button("Invert")
    mo.hstack([inv_iter, inv_momentum, inv_button], justify="start", gap=2)
    return inv_button, inv_iter, inv_momentum


@app.cell
def _(Unavailable, gui, inv_button, inv_iter, inv_momentum, mo, topic, viz):
    if not inv_button.value:
        _out = mo.md(
            "*Press the button: Griffin-Lim runs an STFT and an inverse STFT per iteration.*"
        )
    else:
        _i = gui.run(topic.inversion, n_iter=inv_iter.value, momentum=inv_momentum.value)
        _out = (
            _i
            if isinstance(_i, Unavailable)
            else mo.vstack(
                [
                    gui.figure(
                        viz.eco_media.waveforms(_i["waves"], topic.RATE, seconds=(0.25, 0.27))
                    ),
                    mo.hstack(
                        [
                            mo.vstack([mo.md(f"`{_k}`"), mo.audio(_v.numpy(), rate=topic.RATE)])
                            for _k, _v in _i["waves"].items()
                        ],
                        justify="start",
                        wrap=True,
                    ),
                    gui.facts(_i["facts"]),
                ]
            )
        )
    gui.demo(
        topic.inversion,
        _out,
        note="20 ms of each waveform. Griffin-Lim sounds similar but its phase, hence its waveform, differs.",
    )


@app.cell
def _(Unavailable, gui, mo, topic, viz):
    _d = gui.run(topic.descriptors)
    gui.demo(
        topic.descriptors,
        _d
        if isinstance(_d, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_media.series_panels(
                        [
                            {
                                "x": _d["pitch time"],
                                "series": {
                                    "detect_pitch_frequency": _d["pitch"],
                                    "true f0": _d["true f0"],
                                },
                                "title": "pitch (Hz); silent frames give arbitrary values",
                                "xlabel": "time (s)",
                            },
                            {
                                "series": {"spectral_centroid": _d["centroid"]},
                                "title": "spectral centroid (Hz)",
                                "xlabel": "frame",
                            },
                        ],
                        columns=2,
                    )
                ),
                gui.figure(
                    viz.eco_media.spectrograms(
                        _d["images"], columns=2, shared_scale=False, cmap="RdBu_r"
                    )
                ),
                gui.facts(_d["facts"]),
            ]
        ),
    )


@app.cell
def _(mo):
    va_gain = mo.ui.slider(-30.0, 0.0, value=-6.0, step=1.0, label="gain (dB)", show_value=True)
    va_lead = mo.ui.slider(
        0.0, 1.5, value=0.5, step=0.1, label="silence before and after (s)", show_value=True
    )
    mo.hstack([va_gain, va_lead], justify="start", gap=2)
    return va_gain, va_lead


@app.cell
def _(Unavailable, gui, mo, topic, va_gain, va_lead, viz):
    _v = gui.run(topic.activity_and_loudness, gain_db=va_gain.value, lead_seconds=va_lead.value)
    gui.demo(
        topic.activity_and_loudness,
        _v
        if isinstance(_v, Unavailable)
        else mo.vstack(
            [gui.figure(viz.eco_media.waveforms(_v["waves"], topic.RATE)), gui.facts(_v["facts"])]
        ),
    )


@app.cell
def _(mo):
    kd_mels = mo.ui.slider(10, 80, value=40, step=5, label="num_mel_bins", show_value=True)
    kd_mels
    return (kd_mels,)


@app.cell
def _(Unavailable, gui, kd_mels, mo, topic, viz):
    _k = gui.run(topic.kaldi_compat, num_mel_bins=kd_mels.value)
    gui.demo(
        topic.kaldi_compat,
        _k
        if isinstance(_k, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.eco_media.spectrograms(_k["images"], columns=2, shared_scale=False)),
                gui.facts(_k["facts"]),
            ]
        ),
    )


if __name__ == "__main__":
    app.run()
