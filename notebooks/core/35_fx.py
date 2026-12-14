import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="core/35 · torch.fx")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t35_fx as topic

    return gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    direction = mo.ui.dropdown(
        {"top to bottom": "TB", "left to right": "LR"}, value="top to bottom", label="layout"
    )
    direction
    return (direction,)


@app.cell
def _(direction, gui, mo, topic, viz):
    _r = gui.run(topic.trace_and_inspect)
    _table = [
        {k: row[k] for k in ("op", "name", "target", "args", "kwargs", "users")}
        for row in _r["nodes"]
    ]
    gui.demo(
        topic.trace_and_inspect,
        mo.vstack(
            [
                mo.mermaid(viz.compiler.fx_mermaid(_r["nodes"], direction=direction.value)),
                mo.md("**`gm.code`**"),
                mo.plain_text(_r["code"]),
                mo.accordion(
                    {
                        "The nodes as a table": gui.table(_table),
                        "Graph.print_tabular()": mo.plain_text(_r["print_tabular"]),
                    }
                ),
                gui.facts(
                    {k: v for k, v in _r.items() if k not in ("code", "nodes", "print_tabular")}
                ),
            ]
        ),
        note="Node outlines tell the opcode apart: rounded for `placeholder` and `output`, "
        "double border for `call_module`, slanted for `call_method`, cylinder for `get_attr`, "
        "plain box for `call_function`.",
    )


@app.cell
def _(mo):
    width = mo.ui.slider(2, 8, value=4, label="width", show_value=True)
    width
    return (width,)


@app.cell
def _(gui, mo, topic, viz, width):
    _r = gui.run(topic.build_by_hand, width=width.value)
    gui.demo(
        topic.build_by_hand,
        mo.vstack(
            [
                mo.mermaid(viz.compiler.fx_mermaid(_r["nodes"], direction="LR")),
                mo.plain_text(_r["graph.python_code('self').src"]),
                mo.plain_text(_r["print_readable"]),
                gui.facts({"runs and matches": _r["runs and matches"]}),
            ]
        ),
    )


@app.cell
def _(mo):
    activation = mo.ui.dropdown(["gelu", "tanh", "sigmoid"], value="gelu", label="new activation")
    activation
    return (activation,)


@app.cell
def _(activation, gui, mo, topic):
    _r = gui.run(topic.edit_graph, activation=activation.value)
    gui.demo(
        topic.edit_graph,
        mo.vstack(
            [
                mo.hstack(
                    [
                        mo.vstack([mo.md("**before**"), mo.plain_text(_r["code before"])]),
                        mo.vstack([mo.md("**after**"), mo.plain_text(_r["code after"])]),
                    ],
                    widths="equal",
                ),
                gui.facts({k: v for k, v in _r.items() if not k.startswith("code")}),
            ]
        ),
    )


@app.cell
def _(gui, mo, topic):
    _r = gui.run(topic.tracers)
    gui.demo(
        topic.tracers,
        mo.vstack(
            [
                gui.facts({k: v for k, v in _r.items() if not isinstance(v, dict)}),
                mo.md("**Inside a traced function**"),
                gui.facts(_r["inside a traced function"]),
            ]
        ),
    )


@app.cell
def _(mo):
    batch = mo.ui.slider(1, 64, value=3, label="batch", show_value=True)
    batch
    return (batch,)


@app.cell
def _(batch, gui, mo, topic, viz):
    _r = gui.run(topic.interpret_and_transform, batch=batch.value)
    _times = {row["node"]: row["microseconds"] for row in _r["per node"]}
    gui.demo(
        topic.interpret_and_transform,
        mo.vstack(
            [
                gui.table(_r["per node"]),
                gui.figure(
                    viz.bar_chart(
                        _times,
                        ylabel="microseconds (one run, noisy)",
                        title="time per node, measured by the Interpreter",
                        horizontal=True,
                    )
                ),
                gui.facts({k: v for k, v in _r.items() if k != "per node"}),
            ]
        ),
    )


@app.cell
def _(mo):
    only_wide = mo.ui.switch(value=False, label="filter: only where the tensor is wide")
    only_wide
    return (only_wide,)


@app.cell
def _(gui, mo, only_wide, topic):
    _r = gui.run(topic.rewrite_patterns, only_wide=only_wide.value)
    gui.demo(
        topic.rewrite_patterns,
        mo.vstack(
            [
                gui.facts({k: v for k, v in _r.items() if k != "code after"}),
                mo.plain_text(_r["code after"]),
            ]
        ),
    )


@app.cell
def _(batch, gui, mo, topic):
    _r = gui.run(topic.passes_tour, batch=batch.value)
    gui.demo(
        topic.passes_tour,
        mo.vstack(
            [
                mo.md("**ShapeProp**"),
                gui.facts(_r["ShapeProp"]),
                mo.md("**split_module**"),
                gui.facts(_r["split_module"]),
                gui.facts({k: v for k, v in _r.items() if not isinstance(v, dict)}),
            ]
        ),
        note="The batch slider above also drives the shapes recorded here.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.tracing_limits, gui.table(gui.run(topic.tracing_limits)))


@app.cell
def _(mo):
    decompose = mo.ui.switch(value=True, label="decompose silu")
    mode = mo.ui.dropdown(["real", "fake", "symbolic"], value="real", label="tracing_mode")
    mo.hstack([decompose, mode], justify="start", gap=2)
    return decompose, mode


@app.cell
def _(decompose, gui, mo, mode, topic):
    _r = gui.run(topic.aten_tracing, decompose=decompose.value, mode=mode.value)
    gui.demo(
        topic.aten_tracing,
        mo.vstack(
            [
                gui.facts({k: v for k, v in _r.items() if k != "make_fx code"}),
                mo.plain_text(_r["make_fx code"]),
            ]
        ),
    )


@app.cell
def _(mo):
    a = mo.ui.slider(2, 12, value=5, label="hint for a", show_value=True)
    b = mo.ui.slider(2, 12, value=7, label="hint for b", show_value=True)
    mo.hstack([a, b], justify="start", gap=2)
    return a, b


@app.cell
def _(a, b, gui, mo, topic):
    _r = gui.run(topic.shape_env, a=a.value, b=b.value)
    gui.demo(
        topic.shape_env,
        mo.vstack(
            [
                gui.table(_r["steps"]),
                gui.facts({k: v for k, v in _r.items() if k not in ("steps", "ranges at the end")}),
                gui.facts(_r["ranges at the end"]),
            ]
        ),
        note="Lower the hints until `a + b` is at most 10: the guard flips to the opposite "
        "inequality, because guards record what was true for the example.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.fx_family, gui.table(gui.run(topic.fx_family)))


if __name__ == "__main__":
    app.run()
