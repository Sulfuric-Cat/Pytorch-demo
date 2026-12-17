import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchao/02 · Quantization-aware training",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchao import t02_qat as topic
    from torch_tour.tb import make_writer
    from torch_tour.training import history

    return gui, history, make_writer, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    fq_bits = mo.ui.slider(2, 8, value=4, label="bits", show_value=True)
    fq_group = mo.ui.dropdown({"8": 8, "16": 16, "32": 32, "64": 64}, value="8", label="group")
    mo.hstack([fq_bits, fq_group], justify="start", gap=2)
    return fq_bits, fq_group


@app.cell
def _(fq_bits, fq_group, gui, mo, topic, viz):
    _r = gui.run(topic.fake_quantization, bits=fq_bits.value, group_size=fq_group.value)
    gui.demo(
        topic.fake_quantization,
        _r
        if not isinstance(_r, dict)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_ao.staircase(
                        _r["x"],
                        {
                            f"int{fq_bits.value}, group {fq_group.value}": _r["int fake-quantized"],
                            "float8 e4m3, per row": _r["float8 fake-quantized"],
                        },
                        gradient=_r["gradient"],
                        group_size=fq_group.value,
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        ),
        note="Each group (between the dotted lines) gets its own scale, so its staircase fits "
        "its own range. The output is still float32: fake quantization only restricts the "
        "values. The bars below are the gradient that reaches the input.",
    )


@app.cell
def _(mo):
    pc_bits = mo.ui.slider(2, 8, value=4, label="weight bits", show_value=True)
    pc_bits
    return (pc_bits,)


@app.cell
def _(gui, mo, pc_bits, topic):
    _r = gui.run(topic.prepare_and_convert, bits=pc_bits.value)
    gui.demo(
        topic.prepare_and_convert,
        _r
        if not isinstance(_r, dict)
        else mo.vstack(
            [
                mo.md("**After `QATConfig(base, step='prepare')`**"),
                gui.table(_r["after prepare"]),
                mo.md("**After `QATConfig(base, step=QATStep.CONVERT)`**"),
                gui.table(_r["after convert"]),
                gui.facts(_r["facts"]),
                mo.md("**Which PTQ configs work as a base config**"),
                gui.table(_r["base config support"]),
            ]
        ),
        note="An infinite SQNR between the converted and the fake-quantized model means the "
        "two produce identical logits: training with fake quantization optimises exactly "
        "the model that convert will produce.",
    )


@app.cell
def _(gui, mo, topic):
    _r = gui.run(topic.custom_configs)
    gui.demo(
        topic.custom_configs,
        _r
        if not isinstance(_r, dict)
        else mo.vstack(
            [
                gui.table(_r["after preparing the embedding too"]),
                mo.md("**With Float8FakeQuantizeConfig**"),
                gui.table(_r["Float8FakeQuantizeConfig"]),
                gui.facts(_r["facts"]),
            ]
        ),
    )


@app.cell
def _(gui, mo, topic):
    qat_bits = mo.ui.slider(2, 4, value=2, label="weight bits", show_value=True)
    qat_gran = mo.ui.dropdown(
        list(topic.GRANULARITIES), value="per row (PerAxis(0))", label="granularity"
    )
    qat_steps = mo.ui.slider(30, 400, step=10, value=150, label="QAT steps", show_value=True)
    qat_lr = mo.ui.dropdown({"1e-4": 1e-4, "5e-4": 5e-4, "2e-3": 2e-3}, value="5e-4", label="lr")
    qat_button = gui.run_button("Fine-tune with QAT")
    mo.hstack([qat_bits, qat_gran, qat_steps, qat_lr, qat_button], justify="start", gap=2)
    return qat_bits, qat_button, qat_gran, qat_lr, qat_steps


@app.cell
def _(
    gui,
    history,
    make_writer,
    mo,
    qat_bits,
    qat_button,
    qat_gran,
    qat_lr,
    qat_steps,
    topic,
    viz,
):
    def _train():
        def render(records):
            cols = history(records)
            last = records[-1].metrics
            return mo.hstack(
                [
                    gui.figure(
                        viz.eco_ao.accuracy_race(
                            cols["step"],
                            {"QAT, fake-quantized": cols["QAT (fake-quant) accuracy"]},
                            {"float": last["float accuracy"], "PTQ": last["PTQ accuracy"]},
                            title=f"int{qat_bits.value} weights, {qat_gran.value}",
                        )
                    ),
                    gui.figure(viz.line_chart({"loss": cols["loss"]}, x=cols["step"])),
                ]
            )

        records = gui.live(
            topic.ptq_versus_qat(
                bits=qat_bits.value,
                granularity=qat_gran.value,
                steps=qat_steps.value,
                lr=qat_lr.value,
                writer=make_writer(topic.TOPIC.id),
            ),
            render,
            every=10,
        )
        if not records:
            return mo.md("*No steps ran.*")
        final = records[-1].metrics
        return mo.vstack(
            [
                render(records),
                gui.figure(
                    viz.bar_chart(
                        {
                            "float": final["float accuracy"],
                            "PTQ": final["PTQ accuracy"],
                            "float fine-tune + PTQ": final["float fine-tune, then PTQ"],
                            "QAT converted": final["QAT converted accuracy"],
                        },
                        ylabel="test accuracy",
                        title="after the same number of steps",
                    )
                ),
            ]
        )

    gui.demo(
        topic.ptq_versus_qat,
        _train() if qat_button.value else mo.md("*Press the button to run this demo.*"),
        note="At 2 bits with one scale per row, rounding costs PTQ several points. QAT gets most "
        "of them back in a few dozen steps; the float fine-tune control, quantized the same "
        "way, does not. Runs are logged to TensorBoard under `runs/torchao-02`.",
    )


if __name__ == "__main__":
    app.run()
