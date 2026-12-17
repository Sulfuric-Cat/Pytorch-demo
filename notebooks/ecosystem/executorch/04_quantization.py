import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="executorch/04 · Quantization for edge devices",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.executorch import t04_quantization as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui):
    configs_button = gui.run_button("Quantize with four quantizer settings")
    configs_button
    return (configs_button,)


@app.cell
def _(Unavailable, configs_button, gui, mo, topic, viz):
    def _configs():
        r = gui.run(topic.quantizer_configs)
        if isinstance(r, Unavailable):
            return r
        return mo.vstack(
            [
                gui.table(r["configs"]),
                gui.figure(
                    viz.compiler.stacked_counts(
                        r["q/dq nodes after convert"],
                        title="quantize / dequantize nodes inserted, per quantizer setting",
                    )
                ),
                gui.facts(
                    {k: v for k, v in r.items() if k not in ("configs", "q/dq nodes after convert")}
                ),
            ]
        )

    gui.demo(
        topic.quantizer_configs,
        _configs() if configs_button.value else mo.md("*Press the button to run this demo.*"),
        note="Dynamic quantization has no output activation spec: the result of each linear "
        "stays float, and the input is quantized on the fly from its own range.",
    )


@app.cell
def _(gui, mo, topic):
    scheme = mo.ui.dropdown(list(topic.SCHEMES), value="per-channel static", label="scheme")
    fq_button = gui.run_button("Build both .pte files")
    mo.hstack([scheme, fq_button], justify="start", gap=2)
    return fq_button, scheme


@app.cell
def _(Unavailable, fq_button, gui, mo, scheme, topic, viz):
    def _compare():
        rows = gui.run(topic.float_vs_quantized, scheme=scheme.value)
        if isinstance(rows, Unavailable):
            return rows
        return mo.vstack(
            [
                gui.figure(
                    viz.eco_ao.scorecard(
                        rows,
                        metrics=(
                            (".pte kB", ".pte size (kB)"),
                            ("accuracy", "test accuracy (run by the .pte)"),
                            ("median ms (batch 8)", "median ms per call"),
                        ),
                        name_key="model",
                        baseline="float32",
                        title="the trained classifier as an XNNPACK .pte",
                    )
                ),
                gui.table(rows),
            ]
        )

    gui.demo(
        topic.float_vs_quantized,
        _compare() if fq_button.value else mo.md("*Press the button to run this demo.*"),
        note="The accuracy is measured by running the .pte files in the ExecuTorch runtime, "
        "batch by batch, not by the PyTorch model. Latency is reported only: on a shared "
        "machine it varies between runs.",
    )


if __name__ == "__main__":
    app.run()
