import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="core/26 · Optimizers")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t26_optimizers as topic

    return gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo, topic):
    surface = mo.ui.dropdown(["bowl", "rosenbrock", "saddle"], value="bowl", label="surface")
    condition = mo.ui.slider(1, 100, value=20, label="bowl conditioning", show_value=True)
    race_steps = mo.ui.slider(10, 200, step=10, value=60, label="steps", show_value=True)
    lr_scale = mo.ui.slider(0.1, 3.0, step=0.1, value=1.0, label="lr scale", show_value=True)
    shown = mo.ui.multiselect(
        list(topic.race_table()),
        value=["SGD", "SGD + momentum", "RMSprop", "Adam", "Muon", "LBFGS"],
        label="draw",
    )
    mo.vstack(
        [mo.hstack([surface, condition, race_steps, lr_scale], justify="start", gap=2), shown]
    )
    return condition, lr_scale, race_steps, shown, surface


@app.cell
def _(condition, gui, lr_scale, mo, race_steps, shown, surface, topic, viz):
    _race = gui.run(
        topic.optimizer_race,
        surface=surface.value,
        condition=float(condition.value),
        steps=race_steps.value,
        lr_scale=lr_scale.value,
    )
    _losses = {name: run["loss"] for name, run in _race["runs"].items()}
    gui.demo(
        topic.optimizer_race,
        mo.vstack(
            [
                gui.figure(viz.training.optimizer_paths(_race["grid"], _race["runs"], shown.value)),
                gui.figure(
                    viz.training.curves(
                        _losses,
                        show=shown.value,
                        ylabel="loss",
                        # The saddle's minima are negative, which a plain log axis cannot show.
                        yscale="symlog" if surface.value == "saddle" else "log",
                    )
                ),
                gui.table(_race["table"], page_size=16),
            ]
        ),
        note=(
            "All paths start at the black dot. The table lists every algorithm, the plots only "
            "the selected ones. Raise *lr scale* until something diverges, or raise the "
            "conditioning and watch plain SGD slow down."
        ),
    )


@app.cell
def _(mo):
    knob_surface = mo.ui.dropdown(["bowl", "rosenbrock", "saddle"], value="bowl", label="surface")
    knob_condition = mo.ui.slider(1, 100, value=20, label="bowl conditioning", show_value=True)
    sgd_lr = mo.ui.slider(0.005, 0.15, step=0.005, value=0.05, label="SGD lr", show_value=True)
    momentum = mo.ui.slider(0.0, 0.99, step=0.01, value=0.9, label="momentum", show_value=True)
    nesterov = mo.ui.switch(value=False, label="nesterov")
    adam_lr = mo.ui.slider(0.01, 1.0, step=0.01, value=0.2, label="Adam lr", show_value=True)
    beta1 = mo.ui.slider(0.0, 0.99, step=0.01, value=0.9, label="beta1", show_value=True)
    beta2 = mo.ui.dropdown([0.9, 0.99, 0.999], value=0.999, label="beta2")
    mo.vstack(
        [
            mo.hstack([knob_surface, knob_condition, sgd_lr, momentum, nesterov], justify="start"),
            mo.hstack([adam_lr, beta1, beta2], justify="start", gap=2),
        ]
    )
    return (
        adam_lr,
        beta1,
        beta2,
        knob_condition,
        knob_surface,
        momentum,
        nesterov,
        sgd_lr,
    )


@app.cell
def _(
    adam_lr,
    beta1,
    beta2,
    gui,
    knob_condition,
    knob_surface,
    mo,
    momentum,
    nesterov,
    sgd_lr,
    topic,
    viz,
):
    _k = gui.run(
        topic.knobs,
        surface=knob_surface.value,
        condition=float(knob_condition.value),
        lr=sgd_lr.value,
        momentum=momentum.value,
        nesterov=nesterov.value,
        adam_lr=adam_lr.value,
        beta1=beta1.value,
        beta2=beta2.value,
    )
    gui.demo(
        topic.knobs,
        mo.vstack(
            [
                gui.figure(viz.training.optimizer_paths(_k["grid"], _k["runs"])),
                gui.facts(
                    {
                        "SGD is stable on the bowl below lr =": _k[
                            "SGD stability limit on the bowl (2 / condition)"
                        ],
                        **{
                            f"final loss · {name}": run["loss"][-1]
                            for name, run in _k["runs"].items()
                        },
                        **{
                            f"diverged at step · {name}": run["diverged at step"]
                            for name, run in _k["runs"].items()
                            if run["diverged at step"]
                        },
                    }
                ),
            ]
        ),
        note="Push the SGD lr past the stability limit, then lower the conditioning to rescue it.",
    )


@app.cell
def _(mo):
    ns_steps = mo.ui.slider(1, 12, value=5, label="Muon ns_steps", show_value=True)
    fact_rows = mo.ui.slider(8, 256, step=8, value=64, label="matrix rows", show_value=True)
    fact_cols = mo.ui.slider(8, 256, step=8, value=32, label="matrix cols", show_value=True)
    mo.hstack([ns_steps, fact_rows, fact_cols], justify="start", gap=2)
    return fact_cols, fact_rows, ns_steps


@app.cell
def _(fact_cols, fact_rows, gui, mo, ns_steps, topic, viz):
    _m = gui.run(
        topic.muon_and_adafactor,
        rows=fact_rows.value,
        cols=fact_cols.value,
        ns_steps=ns_steps.value,
    )
    _sv = ("singular values of the gradient", "singular values of Muon's update")
    gui.demo(
        topic.muon_and_adafactor,
        mo.vstack(
            [
                gui.figure(
                    viz.training.grouped_bars(
                        {"gradient": _m[_sv[0]].tolist(), "Muon's update": _m[_sv[1]].tolist()},
                        labels=["σ1", "σ2", "σ3", "σ4"],
                        ylabel="singular value",
                        logy=True,
                    )
                ),
                gui.figure(
                    viz.bar_chart(
                        {
                            "parameters": _m["parameters"],
                            "Adam state": _m["numbers stored: Adam"],
                            "Adafactor state": _m["numbers stored: Adafactor"],
                        },
                        ylabel="numbers stored",
                    )
                ),
                gui.facts({k: v for k, v in _m.items() if k not in _sv}),
            ]
        ),
        note=(
            "Muon replaces a gradient whose singular values differ by orders of magnitude with "
            "an update whose singular values are all close to 1. Adafactor's state grows with "
            "rows + cols, Adam's with rows × cols."
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.base_class, gui.facts(gui.run(topic.base_class)))


@app.cell
def _(mo):
    group_lr = mo.ui.slider(0.01, 0.5, step=0.01, value=0.1, label="lr", show_value=True)
    group_wd = mo.ui.slider(0.0, 1.0, step=0.05, value=0.5, label="weight_decay", show_value=True)
    group_steps = mo.ui.slider(1, 50, value=10, label="steps", show_value=True)
    mo.hstack([group_lr, group_wd, group_steps], justify="start", gap=2)
    return group_lr, group_steps, group_wd


@app.cell
def _(group_lr, group_steps, group_wd, gui, topic):
    gui.demo(
        topic.per_parameter_options,
        gui.table(
            gui.run(
                topic.per_parameter_options,
                lr=group_lr.value,
                weight_decay=group_wd.value,
                steps=group_steps.value,
            )
        ),
        note="Only the two weight matrices shrink, and each by the factor its own group predicts.",
    )


@app.cell
def _(mo):
    lbfgs_iter = mo.ui.slider(1, 20, value=10, label="max_iter per step()", show_value=True)
    lbfgs_iter
    return (lbfgs_iter,)


@app.cell
def _(gui, lbfgs_iter, mo, topic):
    _c = gui.run(topic.closure_lbfgs, max_iter=lbfgs_iter.value)
    gui.demo(
        topic.closure_lbfgs,
        mo.vstack(
            [gui.table(_c["LBFGS"]), gui.facts({k: v for k, v in _c.items() if k != "LBFGS"})]
        ),
        note="One call of `step(closure)` runs the closure many times; count them in the table.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.step_hooks, gui.facts(gui.run(topic.step_hooks)))


@app.cell
def _(gui, mo, topic):
    _i = gui.run(topic.implementations)
    gui.demo(
        topic.implementations,
        mo.vstack(
            [
                gui.table(_i["flags"], page_size=15),
                gui.facts({k: v for k, v in _i.items() if k != "flags"}),
            ]
        ),
        note=(
            "A flag column says whether the constructor accepts the argument. The difference "
            "columns compare five training steps; empty means that implementation does not exist."
        ),
    )


@app.cell
def _(mo):
    decay_lr = mo.ui.slider(0.001, 0.05, step=0.001, value=0.01, label="lr", show_value=True)
    decay_wd = mo.ui.slider(0.01, 1.0, step=0.01, value=0.1, label="weight_decay", show_value=True)
    decay_steps = mo.ui.slider(10, 200, step=10, value=50, label="steps", show_value=True)
    mo.hstack([decay_lr, decay_wd, decay_steps], justify="start", gap=2)
    return decay_lr, decay_steps, decay_wd


@app.cell
def _(decay_lr, decay_steps, decay_wd, gui, mo, topic, viz):
    _d = gui.run(
        topic.adam_vs_adamw,
        lr=decay_lr.value,
        weight_decay=decay_wd.value,
        steps=decay_steps.value,
    )
    gui.demo(
        topic.adam_vs_adamw,
        mo.vstack(
            [
                gui.figure(
                    viz.training.curves(
                        _d["curves"], ylabel="weight (its loss gradient is zero)", height=3.2
                    )
                ),
                gui.facts({k: v for k, v in _d.items() if k not in ("curves", "final")}),
            ]
        ),
        note=(
            "The two Adam curves lie on top of each other although their weight_decay differs "
            "by a factor of 100. The two AdamW curves do what the number says."
        ),
    )


@app.cell
def _(gui, mo, topic):
    _f = gui.run(topic.functional_api)
    gui.demo(
        topic.functional_api,
        mo.vstack([gui.table(_f["rows"], page_size=14), gui.facts({"LBFGS": _f["LBFGS"]})]),
        note="The calls themselves are in `functional_calls()` in the topic module, shown below.",
    )


@app.cell
def _(gui, mo, topic):
    mo.accordion(
        {"functional_calls(): one functional call per algorithm": gui.code(topic.functional_calls)}
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.adamw_bf16_state,
        gui.facts(gui.run(topic.adamw_bf16_state)),
        note="The mixed-dtype step itself only runs on CUDA; elsewhere the refusal is shown.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.swap_in_state, gui.facts(gui.run(topic.swap_in_state)))


@app.cell
def _(mo):
    vocabulary = mo.ui.slider(8, 24, value=12, label="embedding rows", show_value=True)
    vocabulary
    return (vocabulary,)


@app.cell
def _(gui, mo, topic, viz, vocabulary):
    _s = gui.run(topic.sparse_adam, vocabulary=vocabulary.value)
    gui.demo(
        topic.sparse_adam,
        mo.vstack(
            [
                gui.figure(viz.heatmap_grid(_s["moved"], columns=2)),
                gui.facts({k: v for k, v in _s.items() if k != "moved"}),
            ]
        ),
        note=(
            "Each panel shows how far every embedding row moved in one step. In step 2 only "
            "row 2 was used: SparseAdam moves that row alone, Adam also moves rows 1, 3 and 7."
        ),
    )


if __name__ == "__main__":
    app.run()
