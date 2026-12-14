import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="core/33 · torch.export")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t33_export as topic
    from torch_tour.training import history

    return gui, history, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    batch = mo.ui.slider(1, 8, value=2, label="batch", show_value=True)
    size = mo.ui.slider(4, 16, step=2, value=8, label="image size", show_value=True)
    mo.hstack([batch, size], justify="start", gap=2)
    return batch, size


@app.cell
def _(batch, gui, mo, size, topic, viz):
    _r = gui.run(topic.exported_program, batch=batch.value, size=size.value)
    gui.demo(
        topic.exported_program,
        mo.vstack(
            [
                mo.mermaid(viz.compiler.fx_mermaid(_r["nodes"], kinds=_r["node kinds"])),
                mo.accordion(
                    {
                        "Graph signature: inputs": gui.table(_r["inputs"]),
                        "Graph signature: outputs": gui.table(_r["outputs"]),
                        "Signature shortcuts": gui.facts(_r["signature"]),
                        "state_dict (name: shape)": gui.facts(_r["state_dict"]),
                        "The graph as code": mo.plain_text(_r["code"]),
                    }
                ),
                gui.facts(_r["facts"]),
            ]
        ),
        note="One flat graph. Orange inputs are parameters, yellow ones buffers, blue is the "
        "caller's tensor; the third line of each node is the shape export recorded. Change the "
        "batch size: it is baked into every shape.",
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.strict_or_not,
        gui.table(gui.run(topic.strict_or_not)),
        note="Both modes bake Python-side values into the graph. They differ in which Python "
        "they accept.",
    )


@app.cell
def _(mo):
    low = mo.ui.slider(2, 8, value=2, label="min batch", show_value=True)
    high = mo.ui.slider(16, 128, step=16, value=64, label="max batch", show_value=True)
    mo.hstack([low, high], justify="start", gap=2)
    return high, low


@app.cell
def _(gui, high, low, mo, topic):
    _r = gui.run(topic.named_dims, low=low.value, high=high.value)
    gui.demo(
        topic.named_dims,
        mo.vstack(
            [
                gui.facts(
                    {
                        "static: " + k: v for k, v in _r["static input shapes"].items()
                    }
                    | {"dynamic: " + k: v for k, v in _r["dynamic input shapes"].items()}
                    | {"range of " + k: v for k, v in _r["range_constraints"].items()}
                ),
                mo.md("**Calling the programs**"),
                gui.facts(_r["calls"]),
                gui.facts({k: v for k, v in _r.items() if isinstance(v, str)}),
            ]
        ),
        note="The symbol (for example `s77`) stands for the batch size; the range and the "
        "relation between the inputs are checked on every call.",
    )


@app.cell
def _(gui, mo, topic):
    _r = gui.run(topic.dim_hints)
    gui.demo(
        topic.dim_hints,
        mo.vstack(
            [
                gui.facts(_r["hints"]),
                *[
                    mo.vstack([mo.md(f"**{_k}**"), mo.plain_text(_v)])
                    for _k, _v in _r["broken promises"].items()
                ],
            ]
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.shape_helpers, gui.facts(gui.run(topic.shape_helpers)))


@app.cell
def _(mo):
    train_mode = mo.ui.switch(value=True, label="export in train mode")
    train_mode
    return (train_mode,)


@app.cell
def _(gui, mo, topic, train_mode, viz):
    _r = gui.run(topic.decompositions, train_mode=train_mode.value)
    gui.demo(
        topic.decompositions,
        mo.vstack(
            [
                gui.figure(
                    viz.compiler.stacked_counts(
                        _r["operator counts"], title="operators in the graph at each stage"
                    )
                ),
                mo.md("**In-place operators**"),
                gui.facts(_r["in-place operators"]),
                mo.md("**Buffers the program updates (graph_signature.buffers_to_mutate)**"),
                gui.facts(_r["buffers_to_mutate"]),
                gui.facts(
                    {k: v for k, v in _r.items() if k.startswith(("default", "outputs", "dialect"))}
                ),
            ]
        ),
        note="Read one operator row across the colors: `conv2d` exists until the core ATen "
        "stage, where `convolution` replaces it; `linear` becomes `permute` + `addmm` unless "
        "the custom table keeps it.",
    )


@app.cell
def _(mo):
    note = mo.ui.text(value="trained on synthetic data", label="notes.txt")
    note
    return (note,)


@app.cell
def _(gui, note, topic):
    gui.demo(topic.save_and_load, gui.facts(gui.run(topic.save_and_load, note=note.value)))


@app.cell
def _(gui, topic):
    gui.demo(topic.unflatten_and_swap, gui.facts(gui.run(topic.unflatten_and_swap)))


@app.cell
def _(gui, topic):
    gui.demo(topic.pytree_inputs, gui.facts(gui.run(topic.pytree_inputs)))


@app.cell
def _(gui, topic):
    gui.demo(topic.refused_and_fixed, gui.facts(gui.run(topic.refused_and_fixed)))


@app.cell
def _(gui, mo):
    steps = mo.ui.slider(20, 300, step=20, value=60, label="steps", show_value=True)
    lr = mo.ui.dropdown({"0.005": 0.005, "0.02": 0.02, "0.1": 0.1}, value="0.02", label="lr")
    train_button = gui.run_button("Train the exported program")
    mo.hstack([steps, lr, train_button], justify="start", gap=2)
    return lr, steps, train_button


@app.cell
def _(gui, history, lr, mo, steps, topic, train_button, viz):
    def _train():
        def render(records):
            columns = history(records)
            return gui.figure(
                viz.line_chart(
                    {"loss": columns["loss"]},
                    x=columns["step"],
                    ylabel="MSE loss",
                    title="training ep.module()",
                    logy=True,
                )
            )

        records = gui.live(
            topic.train_exported(steps=steps.value, lr=lr.value), render, every=20
        )
        return mo.vstack(
            [
                render(records),
                gui.facts(
                    {
                        "first loss": records[0].loss,
                        "last loss": records[-1].loss,
                        "batch norm batches tracked": records[-1].metrics["bn batches tracked"],
                    }
                ),
            ]
        )

    gui.demo(
        topic.train_exported,
        _train() if train_button.value else mo.md("*Press the button to run this demo.*"),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.export_versus_compile, gui.table(gui.run(topic.export_versus_compile)))


if __name__ == "__main__":
    app.run()
