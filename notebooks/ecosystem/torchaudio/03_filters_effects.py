import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchaudio/03 · Filters, effects and augmentation",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchaudio import t03_filters_effects as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    bq_freq = mo.ui.slider(
        50.0, 6000.0, value=1000.0, step=50.0, label="frequency (Hz)", show_value=True
    )
    bq_q = mo.ui.slider(0.1, 10.0, value=0.707, step=0.05, label="Q", show_value=True)
    bq_gain = mo.ui.slider(-18.0, 18.0, value=6.0, step=1.0, label="gain (dB)", show_value=True)
    mo.hstack([bq_freq, bq_q, bq_gain], justify="start", gap=2)
    return bq_freq, bq_gain, bq_q


@app.cell
def _(Unavailable, bq_freq, bq_gain, bq_q, gui, mo, topic, viz):
    _b = gui.run(topic.biquads, frequency=bq_freq.value, q=bq_q.value, gain_db=bq_gain.value)
    gui.demo(
        topic.biquads,
        _b
        if isinstance(_b, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_media.frequency_responses(
                        _b["responses"],
                        _b["frequencies"],
                        columns=4,
                        cutoff=bq_freq.value,
                        ylim=(-40, 20),
                    )
                ),
                gui.facts(_b["facts"]),
            ]
        ),
        note="Dotted line: the chosen frequency. deemph and riaa ignore the sliders: they are fixed curves, measured at 44.1 kHz and shown up to 8 kHz.",
    )


@app.cell
def _(mo):
    lf_cutoff = mo.ui.slider(
        50.0, 1500.0, value=300.0, step=25.0, label="lowpass cutoff (Hz)", show_value=True
    )
    lf_cutoff
    return (lf_cutoff,)


@app.cell
def _(Unavailable, gui, lf_cutoff, mo, topic, viz):
    _l = gui.run(topic.lfilter_vs_filtfilt, cutoff=lf_cutoff.value)
    gui.demo(
        topic.lfilter_vs_filtfilt,
        _l
        if isinstance(_l, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.eco_media.waveforms(_l["waves"], topic.RATE, overlay=True)),
                gui.facts(_l["facts"]),
            ]
        ),
        note="First 50 ms: a 50 Hz wave plus a 2 kHz wave. The lfilter output lags; the filtfilt output does not.",
    )


@app.cell
def _(mo):
    fx_effect = mo.ui.dropdown(
        ["overdrive", "phaser", "flanger", "contrast", "dcshift"], value="overdrive", label="effect"
    )
    fx_amount = mo.ui.slider(0.0, 1.0, value=0.5, step=0.05, label="amount", show_value=True)
    mo.hstack([fx_effect, fx_amount], justify="start", gap=2)
    return fx_amount, fx_effect


@app.cell
def _(Unavailable, fx_amount, fx_effect, gui, mo, topic, viz):
    _e = gui.run(topic.effects, effect=fx_effect.value, amount=fx_amount.value)
    gui.demo(
        topic.effects,
        _e
        if isinstance(_e, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_media.spectrograms(
                        _e["spectrograms"], extent=(0, 2, 0, 8000), columns=2, vmin=-80
                    )
                ),
                mo.hstack(
                    [
                        mo.vstack(
                            [
                                mo.md(f"`{_k}`"),
                                mo.audio(_v.numpy(), rate=topic.RATE, normalize=False),
                            ]
                        )
                        for _k, _v in _e["waves"].items()
                    ],
                    justify="start",
                ),
                gui.facts(_e["facts"]),
            ]
        ),
    )


@app.cell
def _(mo):
    rv_rt60 = mo.ui.slider(0.05, 1.5, value=0.6, step=0.05, label="RT60 (s)", show_value=True)
    rv_snr = mo.ui.slider(-10.0, 40.0, value=10.0, step=1.0, label="SNR (dB)", show_value=True)
    mo.hstack([rv_rt60, rv_snr], justify="start", gap=2)
    return rv_rt60, rv_snr


@app.cell
def _(Unavailable, gui, mo, rv_rt60, rv_snr, topic, viz):
    _r = gui.run(topic.reverb_and_noise, rt60=rv_rt60.value, snr_db=rv_snr.value)
    gui.demo(
        topic.reverb_and_noise,
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_media.waveforms(
                        {"impulse response": _r["impulse response"]}, topic.RATE
                    )
                ),
                gui.figure(viz.eco_media.waveforms(_r["waves"], topic.RATE)),
                mo.hstack(
                    [
                        mo.vstack([mo.md(f"`{_k}`"), mo.audio(_v.numpy(), rate=topic.RATE)])
                        for _k, _v in _r["waves"].items()
                    ],
                    justify="start",
                ),
                gui.facts(_r["facts"]),
            ]
        ),
    )


@app.cell
def _(gui, mo):
    sp_factor = mo.ui.slider(
        0.5, 2.0, value=1.25, step=0.05, label="speed / stretch factor", show_value=True
    )
    sp_steps = mo.ui.dropdown(
        {"-12": -12, "-7": -7, "+7": 7, "+12": 12}, value="+12", label="pitch shift (semitones)"
    )
    sp_button = gui.run_button("Run")
    mo.hstack([sp_factor, sp_steps, sp_button], justify="start", gap=2)
    return sp_button, sp_factor, sp_steps


@app.cell
def _(Unavailable, gui, mo, sp_button, sp_factor, sp_steps, topic):
    if not sp_button.value:
        _out = mo.md(
            "*Press Run. A 7-semitone shift takes a few seconds (see the cost trap in the docstring).*"
        )
    else:
        _s = gui.run(topic.speed_pitch_stretch, factor=sp_factor.value, n_steps=sp_steps.value)
        _out = (
            _s
            if isinstance(_s, Unavailable)
            else mo.vstack(
                [
                    gui.table(_s["rows"]),
                    mo.hstack(
                        [
                            mo.vstack([mo.md(f"`{_k}`"), mo.audio(_v.numpy(), rate=topic.RATE)])
                            for _k, _v in _s["waves"].items()
                        ],
                        justify="start",
                    ),
                    gui.facts(_s["facts"]),
                ]
            )
        )
    gui.demo(topic.speed_pitch_stretch, _out, note="A 440 Hz tone, 1 s long.")


@app.cell
def _(mo):
    au_time = mo.ui.slider(0, 60, value=20, label="time_mask_param", show_value=True)
    au_freq = mo.ui.slider(0, 32, value=12, label="freq_mask_param", show_value=True)
    au_iid = mo.ui.switch(label="iid_masks", value=False)
    au_shape = mo.ui.dropdown(
        ["linear", "logarithmic", "exponential", "quarter_sine", "half_sine"],
        value="linear",
        label="fade shape",
    )
    au_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([au_time, au_freq, au_iid, au_shape, au_seed], justify="start", gap=2, wrap=True)
    return au_freq, au_iid, au_seed, au_shape, au_time


@app.cell
def _(
    Unavailable,
    au_freq,
    au_iid,
    au_seed,
    au_shape,
    au_time,
    gui,
    mo,
    topic,
    viz,
):
    _a = gui.run(
        topic.augment,
        time_mask=au_time.value,
        freq_mask=au_freq.value,
        iid=au_iid.value,
        fade_shape=au_shape.value,
        seed=au_seed.value,
    )
    gui.demo(
        topic.augment,
        _a
        if isinstance(_a, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.eco_media.spectrograms(_a["masked"], columns=3, ylabel="mel")),
                gui.figure(
                    viz.line_chart(
                        _a["fades"],
                        xlabel="sample",
                        ylabel="gain",
                        title="Fade shapes (3000-sample fades)",
                    )
                ),
                gui.figure(
                    viz.eco_media.waveforms(
                        {f"Fade 4000 samples, {_a['fade_shape']}": _a["faded"]}, topic.RATE
                    )
                ),
                gui.facts(_a["facts"]),
            ]
        ),
        note="Three copies of one log-mel spectrogram. Switch iid_masks on to give each its own masks.",
    )


if __name__ == "__main__":
    app.run()
