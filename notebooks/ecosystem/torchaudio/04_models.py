import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchaudio/04 · Models, losses and alignment",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, tb, training, viz
    from torch_tour.ecosystem.torchaudio import t04_models as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, tb, topic, training, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui):
    zoo_button = gui.run_button("Build every factory on the meta device")
    zoo_button
    return (zoo_button,)


@app.cell
def _(Unavailable, gui, mo, topic, viz, zoo_button):
    _z = gui.run(topic.model_zoo) if zoo_button.value else None
    if _z is None:
        _out = mo.md("*Press the button (about a second: importing and building 21 models).*")
    elif isinstance(_z, Unavailable):
        _out = _z
    else:
        _ok = [r for r in _z if "parameters (M)" in r]
        _out = mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(
                        {r["factory"]: r["parameters (M)"] for r in _ok},
                        ylabel="parameters (millions, log scale)",
                        horizontal=True,
                        logy=True,
                    )
                ),
                gui.table(_z, page_size=25),
            ]
        )
    gui.demo(topic.model_zoo, _out)


@app.cell
def _(gui, mo, topic):
    fw_models = mo.ui.multiselect(
        list(topic.SMALL_MODELS),
        value=["Conformer", "ConvTasNet", "Emformer", "DeepSpeech"],
        label="models",
    )
    fw_button = gui.run_button("Build and run")
    mo.hstack([fw_models, fw_button], justify="start", gap=2)
    return fw_button, fw_models


@app.cell
def _(fw_button, fw_models, gui, mo, topic):
    if not fw_button.value or not fw_models.value:
        _out = mo.md(
            "*Pick models and press the button. SquimSubjective contains a full WavLM base (slow).*"
        )
    else:
        _out = gui.table(gui.run(topic.forward_passes, names=",".join(fw_models.value)))
    gui.demo(
        topic.forward_passes,
        _out,
        note="All weights are random: only shapes and parameter counts mean anything.",
    )


@app.cell
def _(gui, mo):
    rn_steps = mo.ui.slider(10, 200, value=60, step=10, label="steps", show_value=True)
    rn_lr = mo.ui.dropdown(
        {"0.003": 0.003, "0.01": 0.01, "0.03": 0.03}, value="0.01", label="learning rate"
    )
    rn_log = mo.ui.switch(label="log to TensorBoard", value=False)
    rn_button = gui.run_button("Train")
    mo.hstack([rn_steps, rn_lr, rn_log, rn_button], justify="start", gap=2)
    return rn_button, rn_log, rn_lr, rn_steps


@app.cell
def _(gui, mo, rn_button, rn_log, rn_lr, rn_steps, tb, topic, training, viz):
    def _train():
        _writer = tb.make_writer(topic.TOPIC.id) if rn_log.value else None
        _steps = topic.rnnt_memorise(steps=rn_steps.value, lr=rn_lr.value, writer=_writer)

        def _render(records):
            _h = training.history(records)
            return gui.figure(
                viz.eco_media.series_panels(
                    [
                        {
                            "x": _h["step"],
                            "series": {"RNN-T loss": _h["loss"]},
                            "title": "loss",
                            "logy": True,
                            "xlabel": "step",
                        },
                        {
                            "x": _h["step"],
                            "series": {"beam search output == transcript": _h["beam search exact"]},
                            "title": "decoded exactly (checked every 20 steps)",
                            "xlabel": "step",
                        },
                    ],
                    columns=2,
                )
            )

        _records = gui.live(_steps, _render, every=5, title="Training the RNN-T")
        if _writer is not None:
            _writer.close()
        return _render(_records) if _records else mo.md("")

    _out = (
        _train()
        if rn_button.value
        else mo.md("*Press **Train** (a few seconds; each step runs the whole transducer).*")
    )
    gui.demo(
        topic.rnnt_memorise,
        _out,
        note="The transcript is 3 1 4 1 5 2 6. With logging on, run `uv run tensorboard --logdir runs`.",
    )


@app.cell
def _(gui):
    rp_button = gui.run_button("Build the transducer and run each piece")
    rp_button
    return (rp_button,)


@app.cell
def _(gui, mo, rp_button, topic):
    gui.demo(
        topic.rnnt_pieces,
        gui.facts(gui.run(topic.rnnt_pieces))
        if rp_button.value
        else mo.md("*Press the button (one to two seconds).*"),
    )


@app.cell
def _(mo):
    fa_text = mo.ui.text(value="HELLO", label="transcript (letters)")
    fa_noise = mo.ui.slider(0.0, 4.0, value=1.0, step=0.25, label="noise", show_value=True)
    fa_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([fa_text, fa_noise, fa_seed], justify="start", gap=2)
    return fa_noise, fa_seed, fa_text


@app.cell
def _(Unavailable, fa_noise, fa_seed, fa_text, gui, mo, topic, viz):
    _text = "".join(c for c in fa_text.value.upper() if c.isalpha())[:12] or "HELLO"
    _a = gui.run(topic.forced_alignment, transcript=_text, noise=fa_noise.value, seed=fa_seed.value)
    gui.demo(
        topic.forced_alignment,
        _a
        if isinstance(_a, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_media.alignment(
                        _a["emission"],
                        _a["labels"],
                        _a["spans"],
                        title="emission (log probabilities) and the aligned spans",
                    )
                ),
                mo.md(f"Frame labels: `{_a['frame labels']}`"),
                gui.table(_a["rows"]),
            ]
        ),
        note="Raise the noise until the alignment starts to drift from the true spans.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.ctc_decoders, gui.run(topic.ctc_decoders))


if __name__ == "__main__":
    app.run()
