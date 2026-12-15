import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="core/36 · ONNX export")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t36_onnx as topic
    from torch_tour.env import Unavailable

    def shown(result, render):
        """Render a result, or pass an Unavailable on for gui.demo to explain."""
        return result if isinstance(result, Unavailable) else render(result)

    return Unavailable, gui, mo, shown, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui, mo):
    batch = mo.ui.slider(1, 8, value=2, label="batch", show_value=True)
    size = mo.ui.slider(4, 16, step=2, value=8, label="image size", show_value=True)
    tour_button = gui.run_button("Export to ONNX")
    mo.hstack([batch, size, tour_button], justify="start", gap=2)
    return batch, size, tour_button


@app.cell
def _(Unavailable, batch, gui, mo, size, topic, tour_button, viz):
    def _tour():
        r = gui.run(topic.onnx_program_tour, batch=batch.value, size=size.value)
        if isinstance(r, Unavailable):
            return r
        return mo.vstack(
            [
                mo.mermaid(viz.compiler.fx_mermaid(r["graph rows"], direction="LR")),
                gui.facts({k: v for k, v in r.items() if k not in ("graph rows", "exporter log")}),
                mo.accordion({"What the exporter printed": mo.plain_text(r["exporter log"])}),
            ]
        )

    gui.demo(
        topic.onnx_program_tour,
        _tour() if tour_button.value else mo.md("*Press the button to run this demo.*"),
        note="Blue is the graph input, yellow the initializers (weights and constants), white "
        "the ONNX operators. Batch norm is gone: the optimizer folded it into the Conv weights. "
        "`val_10` is the axes argument of ReduceMean, an input since opset 18. The batch axis "
        "is named `batch`, so the slider changes only the fixed sizes.",
    )


@app.cell
def _(gui, mo):
    batches = mo.ui.text(value="1,2,7,32", label="batch sizes (comma separated)")
    ort_button = gui.run_button("Compare with ONNX Runtime")
    mo.hstack([batches, ort_button], justify="start", gap=2)
    return batches, ort_button


@app.cell
def _(Unavailable, batches, gui, mo, ort_button, topic, viz):
    def _compare():
        r = gui.run(topic.torch_vs_onnxruntime, batches=batches.value)
        if isinstance(r, Unavailable):
            return r
        diffs = {f"batch {row['batch']}": row["max abs difference"] for row in r["runs"]}
        return mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(
                        diffs, ylabel="max |onnxruntime - torch|", title="float32 rounding only"
                    )
                ),
                gui.table(r["runs"]),
                gui.facts({k: v for k, v in r.items() if k != "runs"}),
            ]
        )

    gui.demo(
        topic.torch_vs_onnxruntime,
        _compare() if ort_button.value else mo.md("*Press the button to run this demo.*"),
        note="One file, several batch sizes. Differences of about 1e-7 are float32 rounding: "
        "the two runtimes use different kernels, which sum in a different order.",
    )


@app.cell
def _(gui, mo):
    model = mo.ui.dropdown(
        ["transformer layer", "conv net"], value="transformer layer", label="model"
    )
    opset = mo.ui.dropdown(
        {str(v): v for v in (18, 19, 20, 21, 22, 23)}, value="20", label="opset_version"
    )
    hist_button = gui.run_button("Count the operators")
    mo.hstack([model, opset, hist_button], justify="start", gap=2)
    return hist_button, model, opset


@app.cell
def _(Unavailable, gui, hist_button, mo, model, opset, topic, viz):
    def _histogram():
        r = gui.run(topic.operator_histogram, model=model.value, opset_version=opset.value)
        if isinstance(r, Unavailable):
            return r
        kilobytes = {k: v / 1000 for k, v in r["serialized bytes"].items()}
        return mo.vstack(
            [
                gui.figure(
                    viz.compiler.ops_and_sizes(
                        r["operator counts"], kilobytes, title="ONNX operators and file size"
                    )
                ),
                gui.facts(r["facts"]),
            ]
        )

    gui.demo(
        topic.operator_histogram,
        _histogram() if hist_button.value else mo.md("*Press the button to run this demo.*"),
        note="The optimizer folds constants (all the Constant, Shape, Concat and Slice nodes that "
        "only compute fixed sizes) and removes no-ops. Look at the size breakdown: in a small "
        "model most bytes are per-node metadata (source locations, module paths), not weights.",
    )


@app.cell
def _(gui):
    options_button = gui.run_button("Export with report and verify")
    options_button
    return (options_button,)


@app.cell
def _(Unavailable, gui, mo, options_button, topic):
    def _options():
        r = gui.run(topic.export_options)
        if isinstance(r, Unavailable):
            return r
        rows = [{"save(...)": k} | v for k, v in r["save variants"].items()]
        return mo.vstack(
            [
                gui.facts(
                    {k: v for k, v in r.items() if k not in ("report head", "save variants")}
                ),
                mo.md("**Saving: where the weights end up**"),
                gui.table(rows),
                mo.accordion({"Start of the markdown report": mo.md(r["report head"])}),
            ]
        )

    gui.demo(
        topic.export_options,
        _options() if options_button.value else mo.md("*Press the button to run this demo.*"),
    )


@app.cell
def _(gui, mo):
    axis_name = mo.ui.text(value="N", label="new name of the batch axis")
    ep_button = gui.run_button("Export from an ExportedProgram")
    mo.hstack([axis_name, ep_button], justify="start", gap=2)
    return axis_name, ep_button


@app.cell
def _(axis_name, ep_button, gui, mo, shown, topic):
    gui.demo(
        topic.from_exported_program,
        shown(gui.run(topic.from_exported_program, axis_name=axis_name.value), gui.facts)
        if ep_button.value
        else mo.md("*Press the button to run this demo.*"),
        note="Exporting an ExportedProgram skips the capture step: the log starts at "
        "decompositions.",
    )


@app.cell
def _(gui):
    observer_button = gui.run_button("Run ExportableModule and InputObserver")
    observer_button
    return (observer_button,)


@app.cell
def _(gui, mo, observer_button, shown, topic):
    gui.demo(
        topic.exportable_and_observer,
        shown(gui.run(topic.exportable_and_observer), gui.facts)
        if observer_button.value
        else mo.md("*Press the button to run this demo.*"),
        note="The observer saw batch sizes 2, 5 and 3; the first call becomes the example "
        "input and the varying axis becomes `Dim.DYNAMIC`.",
    )


@app.cell
def _(gui, mo):
    heads = mo.ui.dropdown({"1": 1, "2": 2, "4": 4}, value="2", label="attention heads")
    custom_button = gui.run_button("Export the custom operators")
    mo.hstack([heads, custom_button], justify="start", gap=2)
    return custom_button, heads


@app.cell
def _(custom_button, gui, heads, mo, shown, topic):
    gui.demo(
        topic.custom_operators,
        shown(gui.run(topic.custom_operators, heads=heads.value), gui.facts)
        if custom_button.value
        else mo.md("*Press the button to run this demo.*"),
        note="`symbolic` writes a node the exporter cannot check; the file is valid ONNX, "
        "but only a runtime with a kernel for `custom_domain` can run it.",
    )


@app.cell
def _(gui):
    translation_button = gui.run_button("Export with a custom translation")
    translation_button
    return (translation_button,)


@app.cell
def _(gui, mo, shown, topic, translation_button):
    gui.demo(
        topic.custom_translation,
        shown(gui.run(topic.custom_translation), gui.facts)
        if translation_button.value
        else mo.md("*Press the button to run this demo.*"),
    )


if __name__ == "__main__":
    app.run()
