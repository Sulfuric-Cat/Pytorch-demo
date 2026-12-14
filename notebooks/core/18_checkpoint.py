import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="core/18 · Gradient checkpointing")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t18_checkpoint as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui, topic):
    gui.demo(
        topic.checkpoint_basics,
        gui.facts(gui.run(topic.checkpoint_basics)),
        note="One execution in the forward pass, a second one when backward reaches the block.",
    )


@app.cell
def _(mo):
    segments = mo.ui.slider(0, 16, value=4, label="segments (0 = off)", show_value=True)
    depth = mo.ui.slider(4, 32, step=4, value=16, label="depth", show_value=True)
    mo.hstack([segments, depth], justify="start", gap=2)
    return depth, segments


@app.cell
def _(depth, gui, mo, segments, topic, viz):
    _r = gui.run(topic.segment_sweep, segments=segments.value, depth=depth.value)
    gui.demo(
        topic.segment_sweep,
        mo.vstack(
            [
                gui.figure(
                    viz.autograd.tradeoff_figure(_r["rows"], current=_r["chosen"]["segments"])
                ),
                gui.facts(
                    {**_r["chosen"], **{k: v for k, v in _r.items() if k not in ("rows", "chosen")}}
                ),
                gui.table(_r["rows"]),
            ]
        ),
        note="Memory is lowest near √depth segments. One segment saves nothing (the last segment "
        "is never checkpointed), and one segment per layer holds every input again while "
        "running almost everything twice.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.early_stop, gui.facts(gui.run(topic.early_stop)))


@app.cell
def _(mo):
    debug = mo.ui.switch(value=False, label="debug mode")
    debug_lines = mo.ui.slider(5, 60, step=5, value=15, label="lines shown", show_value=True)
    mo.hstack([debug, debug_lines], justify="start", gap=2)
    return debug, debug_lines


@app.cell
def _(debug, debug_lines, gui, mo, topic):
    _r = gui.run(topic.recompute_mismatch, debug=debug.value, lines=debug_lines.value)
    gui.demo(
        topic.recompute_mismatch,
        mo.vstack(
            [
                mo.plain_text(_r["different shape"]),
                gui.facts({k: v for k, v in _r.items() if k != "different shape"}),
            ]
        ),
        note="The second case is the dangerous one: no error, and a gradient that is wrong.",
    )


@app.cell
def _(mo):
    save = mo.ui.dropdown(["exp", "sin", "nothing"], value="exp", label="operator to save")
    save
    return (save,)


@app.cell
def _(gui, save, topic):
    gui.demo(
        topic.selective_checkpointing,
        gui.facts(gui.run(topic.selective_checkpointing, save=save.value)),
        note="Saving `exp` removes both `exp` calls from the backward pass; saving `nothing` is "
        "plain checkpointing.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.graph_exec_group, gui.facts(gui.run(topic.graph_exec_group)))


@app.cell
def _(gui, mo, topic):
    _r = gui.run(topic.pitfalls)
    gui.demo(
        topic.pitfalls,
        mo.vstack(
            [_item for _k, _v in _r.items() for _item in (mo.md(f"**{_k}**"), gui.facts(_v))]
        ),
    )


@app.cell
def _(gui, mo):
    budget_depth = mo.ui.slider(2, 8, value=6, label="depth", show_value=True)
    # Every budget is compiled separately, which takes seconds: wait for the button.
    budget_button = gui.run_button("Compile with three budgets")
    mo.hstack([budget_depth, budget_button], justify="start", gap=2)
    return budget_button, budget_depth


@app.cell
def _(Unavailable, budget_button, budget_depth, gui, mo, topic, viz):
    if budget_button.value:
        _r = gui.run(topic.compiled_memory_budget, depth=budget_depth.value)
        _out = (
            _r
            if isinstance(_r, Unavailable)
            else mo.vstack(
                [
                    gui.figure(
                        viz.bar_chart(
                            {
                                f"budget {_row['budget']}": _row["kilobytes saved"]
                                for _row in _r["rows"]
                            },
                            ylabel="kB of activations saved for backward",
                        )
                    ),
                    gui.table(_r["rows"]),
                    gui.facts({k: v for k, v in _r.items() if k != "rows"}),
                ]
            )
        )
    else:
        _out = mo.md("*Press the button to run this demo.*")
    gui.demo(topic.compiled_memory_budget, _out)


if __name__ == "__main__":
    app.run()
