import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="executorch/01 · Export, edge dialect and the `.pte` file",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.executorch import t01_export as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    model = mo.ui.dropdown(["conv net", "residual MLP"], value="conv net", label="model")
    model
    return (model,)


@app.cell
def _(gui, mo, model, topic, viz):
    _r = gui.run(topic.edge_program, model=model.value)
    gui.demo(
        topic.edge_program,
        _r
        if not isinstance(_r, dict)
        else mo.vstack(
            [
                mo.mermaid(viz.compiler.fx_mermaid(_r["rows"], direction="LR")),
                gui.figure(
                    viz.compiler.stacked_counts(_r["operators"], title="operators before and after")
                ),
                gui.facts(_r["facts"]),
            ]
        ),
        note="`linear` becomes `permute_copy` + `addmm` and `conv2d` becomes `convolution`: the "
        "edge dialect uses the smaller core ATen set, so a runtime needs fewer kernels.",
    )


@app.cell
def _(mo):
    pte_batch = mo.ui.slider(1, 16, value=2, label="batch", show_value=True)
    pte_batch
    return (pte_batch,)


@app.cell
def _(gui, mo, pte_batch, topic):
    _r = gui.run(topic.pte_file, batch=pte_batch.value)
    gui.demo(
        topic.pte_file,
        _r
        if not isinstance(_r, dict)
        else mo.vstack(
            [
                gui.facts(_r["facts"]),
                mo.md("**Instructions of `forward`**"),
                gui.table(_r["instructions"]),
                mo.accordion(
                    {
                        "The final graph (out variants and memory.alloc)": mo.plain_text(
                            _r["code"]
                        ),
                        "dump_executorch_program()": mo.plain_text(_r["dump"]),
                    }
                ),
            ]
        ),
        note="Every instruction is a kernel call with value ids as arguments; ids refer to "
        "tensors, ints and lists stored in the program. Change the batch: the planned arena "
        "grows, the weights stay the same.",
    )


@app.cell
def _(mo, topic):
    algorithm = mo.ui.dropdown(list(topic.ALGORITHMS), value="greedy", label="algorithm")
    width = mo.ui.slider(16, 256, step=16, value=64, label="hidden width", show_value=True)
    mo.hstack([algorithm, width], justify="start", gap=2)
    return algorithm, width


@app.cell
def _(algorithm, gui, mo, topic, viz, width):
    _r = gui.run(topic.memory_plan, algorithm=algorithm.value, width=width.value)
    gui.demo(
        topic.memory_plan,
        _r
        if not isinstance(_r, dict)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_ao.memory_timeline(
                        _r["tensors"],
                        arena=_r["facts"]["planned arena (bytes)"],
                        title=f"{algorithm.value} memory plan",
                    )
                ),
                gui.facts(_r["facts"]),
                gui.table(_r["tensors"]),
            ]
        ),
        note="With greedy, boxes stack on the same bytes whenever their time ranges do not "
        "overlap. Naive gives each tensor its own bytes, so the arena equals the sum of all "
        "tensor sizes.",
    )


@app.cell
def _(gui):
    methods_button = gui.run_button("Build a two-method program")
    methods_button
    return (methods_button,)


@app.cell
def _(Unavailable, gui, methods_button, mo, topic, viz):
    def _methods():
        r = gui.run(topic.multi_method)
        if isinstance(r, Unavailable):
            return r
        return mo.vstack(
            [
                gui.facts(r["facts"]),
                gui.figure(viz.compiler.stacked_counts(r["operators per method"])),
            ]
        )

    gui.demo(
        topic.multi_method,
        _methods() if methods_button.value else mo.md("*Press the button to run this demo.*"),
    )


if __name__ == "__main__":
    app.run()
