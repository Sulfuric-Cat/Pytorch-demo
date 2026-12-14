import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/16 · Forward-mode AD and the functional API",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t16_forward_ad as topic

    return gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    direction = mo.ui.slider(0, 2, value=0, label="input direction (column of J)", show_value=True)
    direction
    return (direction,)


@app.cell
def _(direction, gui, topic):
    gui.demo(
        topic.dual_numbers,
        gui.facts(gui.run(topic.dual_numbers, direction=direction.value)),
        note="f(x) = [x0·x1, sin(x1)·x2] at x = (1, 2, 3). The tangent of the output is one column "
        "of the Jacobian; move the slider to get the others.",
    )


@app.cell
def _(mo):
    jvp_width = mo.ui.slider(2, 12, value=6, label="outputs", show_value=True)
    jvp_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([jvp_width, jvp_seed], justify="start", gap=2)
    return jvp_seed, jvp_width


@app.cell
def _(gui, jvp_seed, jvp_width, mo, topic, viz):
    _r = gui.run(topic.jvp_one_pass, width=jvp_width.value, seed=jvp_seed.value)
    _vectors = {k: v.tolist() for k, v in _r.items() if not k.startswith("max")}
    gui.demo(
        topic.jvp_one_pass,
        mo.vstack(
            [
                gui.figure(
                    viz.autograd.grouped_bars(
                        _vectors,
                        xlabel="output component",
                        ylabel="directional derivative",
                        title="J·v by three methods",
                    )
                ),
                gui.facts({k: v for k, v in _r.items() if k.startswith("max")}),
            ]
        ),
    )


@app.cell
def _(mo):
    cost_inputs = mo.ui.slider(1, 12, value=6, label="inputs", show_value=True)
    cost_outputs = mo.ui.slider(1, 12, value=3, label="outputs", show_value=True)
    mo.hstack([cost_inputs, cost_outputs], justify="start", gap=2)
    return cost_inputs, cost_outputs


@app.cell
def _(cost_inputs, cost_outputs, gui, mo, topic, viz):
    _r = gui.run(topic.mode_cost, inputs=cost_inputs.value, outputs=cost_outputs.value)
    gui.demo(
        topic.mode_cost,
        mo.vstack(
            [
                gui.facts({**_r["chosen"], "cheaper mode": _r["cheaper mode"]}),
                gui.figure(
                    viz.autograd.signed_heatmap(
                        _r["jacobian"],
                        title="the Jacobian: forward fills columns, reverse fills rows",
                        xlabel="inputs",
                        ylabel="outputs",
                    )
                ),
                gui.figure(
                    viz.autograd.pass_count_figure(
                        _r["sweep"], title="passes needed, measured for five shapes"
                    )
                ),
            ]
        ),
    )


@app.cell
def _(mo):
    hvp_n = mo.ui.slider(2, 8, value=5, label="n", show_value=True)
    hvp_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([hvp_n, hvp_seed], justify="start", gap=2)
    return hvp_n, hvp_seed


@app.cell
def _(gui, hvp_n, hvp_seed, mo, topic, viz):
    _r = gui.run(topic.hessian_vector_product, n=hvp_n.value, seed=hvp_seed.value)
    gui.demo(
        topic.hessian_vector_product,
        mo.vstack(
            [
                gui.facts({k: v for k, v in _r.items() if k != "hessian"}),
                gui.figure(
                    viz.autograd.signed_heatmap(
                        _r["hessian"], title="the Hessian the products never had to build"
                    )
                ),
            ]
        ),
    )


@app.cell
def _(mo):
    jac_vectorize = mo.ui.switch(value=False, label="vectorize")
    jac_strategy = mo.ui.dropdown(
        ["reverse-mode", "forward-mode"], value="reverse-mode", label="strategy"
    )
    mo.hstack([jac_vectorize, jac_strategy], justify="start", gap=2)
    return jac_strategy, jac_vectorize


@app.cell
def _(gui, jac_strategy, jac_vectorize, mo, topic, viz):
    _r = gui.run(
        topic.functional_jacobian, vectorize=jac_vectorize.value, strategy=jac_strategy.value
    )
    gui.demo(
        topic.functional_jacobian,
        mo.vstack(
            [
                gui.figure(
                    viz.autograd.signed_heatmap(
                        _r["jacobian"], title="Jacobian", xlabel="inputs", ylabel="outputs"
                    )
                ),
                gui.facts({k: v for k, v in _r.items() if k != "jacobian"}),
            ]
        ),
        note="Choose `forward-mode` with `vectorize` off to see the error the docs warn about.",
    )


@app.cell
def _(mo):
    hess_n = mo.ui.slider(2, 9, value=5, label="n", show_value=True)
    hess_forward = mo.ui.switch(value=False, label="forward over reverse")
    mo.hstack([hess_n, hess_forward], justify="start", gap=2)
    return hess_forward, hess_n


@app.cell
def _(gui, hess_forward, hess_n, mo, topic, viz):
    _r = gui.run(topic.functional_hessian, n=hess_n.value, forward_over_reverse=hess_forward.value)
    gui.demo(
        topic.functional_hessian,
        mo.vstack(
            [
                gui.figure(viz.autograd.signed_heatmap(_r["hessian"], title="Hessian")),
                gui.facts({k: v for k, v in _r.items() if k != "hessian"}),
            ]
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.functional_products, gui.table(gui.run(topic.functional_products)))


@app.cell
def _(mo):
    both_n = mo.ui.slider(4, 64, step=4, value=16, label="n", show_value=True)
    both_n
    return (both_n,)


@app.cell
def _(both_n, gui, mo, topic, viz):
    _r = gui.run(topic.both_apis, n=both_n.value)
    _ms = _r["milliseconds (noisy, do not compare closely)"]
    gui.demo(
        topic.both_apis,
        mo.vstack(
            [
                gui.facts({k: v for k, v in _r.items() if k.endswith("agree")}),
                gui.figure(viz.autograd.signed_heatmap(_r["jacobian"], title="the Jacobian")),
                mo.md("**Milliseconds for one call (noisy; reported, not compared)**"),
                gui.facts(_ms),
            ]
        ),
    )


if __name__ == "__main__":
    app.run()
