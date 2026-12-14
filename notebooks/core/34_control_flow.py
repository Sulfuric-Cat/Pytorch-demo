import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/34 · Control flow operators and symbolic numbers",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t34_control_flow as topic

    return gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    shift = mo.ui.slider(-1.0, 1.0, step=0.25, value=0.5, label="shift", show_value=True)
    shift
    return (shift,)


@app.cell
def _(gui, shift, topic):
    gui.demo(
        topic.cond_eager,
        gui.facts(gui.run(topic.cond_eager, shift=shift.value)),
        note="Move `shift` below zero: the sum turns negative and the other branch runs.",
    )


@app.cell
def _(mo):
    predicate = mo.ui.dropdown(
        ["data", "dynamic shape", "static shape"], value="data", label="predicate depends on"
    )
    predicate
    return (predicate,)


@app.cell
def _(gui, mo, predicate, topic):
    _r = gui.run(topic.cond_exported, predicate=predicate.value)
    gui.demo(
        topic.cond_exported,
        mo.vstack(
            [
                mo.md("**Top-level graph**"),
                mo.plain_text(_r["top-level graph"]),
                *[
                    mo.vstack([mo.md(f"**{_name}**"), mo.plain_text(_code)])
                    for _name, _code in _r["branch subgraphs"].items()
                ],
                gui.facts(
                    {"cond operators in the graph": _r["cond operators in the graph"]}
                    | _r["program agrees with eager on"]
                ),
            ]
        ),
        note="With a static shape the predicate is already decided while tracing: no `cond` "
        "is left and the program is wrong for other lengths (it refuses them).",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.cond_rules, gui.table(gui.run(topic.cond_rules)))


@app.cell
def _(mo):
    iterations = mo.ui.slider(0, 8, value=3, label="eager iterations", show_value=True)
    exported_iterations = mo.ui.slider(
        0, 16, value=10, label="iterations for the exported program", show_value=True
    )
    mo.hstack([iterations, exported_iterations], justify="start", gap=2)
    return exported_iterations, iterations


@app.cell
def _(exported_iterations, gui, iterations, mo, topic):
    _r = gui.run(
        topic.while_loop_demo,
        iterations=iterations.value,
        exported_iterations=exported_iterations.value,
    )
    gui.demo(
        topic.while_loop_demo,
        mo.vstack(
            [
                gui.facts({k: v for k, v in _r.items() if k != "top-level graph"}),
                mo.plain_text(_r["top-level graph"]),
            ]
        ),
    )


@app.cell
def _(mo):
    length = mo.ui.slider(2, 8, value=5, label="n", show_value=True)
    length
    return (length,)


@app.cell
def _(gui, length, topic):
    gui.demo(topic.other_operators, gui.facts(gui.run(topic.other_operators, n=length.value)))


@app.cell
def _(mo):
    rows = mo.ui.slider(2, 8, value=3, label="rows", show_value=True)
    cols = mo.ui.slider(2, 8, value=4, label="cols", show_value=True)
    mo.hstack([rows, cols], justify="start", gap=2)
    return cols, rows


@app.cell
def _(cols, gui, rows, topic):
    gui.demo(
        topic.symbolic_numbers,
        gui.table(gui.run(topic.symbolic_numbers, rows=rows.value, cols=cols.value)),
        note="`s75` and `s96` are the symbols for the two sizes. The symbolic value is an "
        "expression; the hint is what it evaluates to for the example input.",
    )


@app.cell
def _(mo):
    batch = mo.ui.slider(3, 8, value=3, label="batch", show_value=True)
    batch
    return (batch,)


@app.cell
def _(batch, gui, mo, topic):
    _r = gui.run(topic.symbols_and_guards, batch=batch.value)
    gui.demo(
        topic.symbols_and_guards,
        mo.vstack(
            [
                gui.facts({k: v for k, v in _r.items() if not isinstance(v, dict)}),
                mo.md("**Nodes that carry a symbolic number**"),
                gui.facts(_r["nodes that carry a symbolic number"]),
                mo.md("**Input shapes and range constraints**"),
                gui.facts(_r["input shapes in the exported program"] | _r["range_constraints"]),
            ]
        ),
    )


@app.cell
def _(mo):
    threshold = mo.ui.slider(1, 8, value=4, label="threshold", show_value=True)
    threshold
    return (threshold,)


@app.cell
def _(gui, mo, threshold, topic, viz):
    _r = gui.run(topic.data_dependent, threshold=threshold.value)
    _counts = {
        "with torch._check": len(_r["with torch._check: operators"]),
        "with guard_or_false": len(_r["with guard_or_false: operators"]),
    }
    gui.demo(
        topic.data_dependent,
        mo.vstack(
            [
                gui.facts({k: v for k, v in _r.items() if not isinstance(v, dict)}),
                gui.facts(_r["with torch._check: range of u0"]),
                gui.figure(
                    viz.bar_chart(
                        _counts,
                        ylabel="operators in the exported graph",
                        title="torch._check adds runtime asserts",
                    )
                ),
            ]
        ),
        note="`u0` is the unbacked symbol for `n.item()`: a number with no hint.",
    )


@app.cell
def _(mo):
    upper = mo.ui.slider(2, 100, value=10, label="upper bound", show_value=True)
    upper
    return (upper,)


@app.cell
def _(gui, mo, topic, upper):
    _r = gui.run(topic.constrain_ranges, upper=upper.value)
    _key = "range of k = n.item() in an exported program"
    gui.demo(
        topic.constrain_ranges,
        mo.vstack(
            [
                mo.md("**On plain Python ints**"),
                gui.facts(_r["eager"]),
                mo.md("**Range of `k = n.item()` in an exported program**"),
                gui.facts({k: v["u0"] for k, v in _r[_key].items()}),
                gui.facts({k: v for k, v in _r.items() if not isinstance(v, dict)}),
            ]
        ),
    )


if __name__ == "__main__":
    app.run()
