import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="core/17 · torch.func transforms")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t17_func as topic

    return gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    grad_point = mo.ui.slider(-3.0, 3.0, step=0.5, value=2.0, label="x[1]", show_value=True)
    grad_point
    return (grad_point,)


@app.cell
def _(grad_point, gui, topic):
    gui.demo(
        topic.grad_transforms,
        gui.facts(gui.run(topic.grad_transforms, point=grad_point.value)),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.products, gui.facts(gui.run(topic.products)))


@app.cell
def _(mo):
    jac_inputs = mo.ui.slider(1, 12, value=4, label="inputs", show_value=True)
    jac_outputs = mo.ui.slider(1, 16, value=12, label="outputs", show_value=True)
    mo.hstack([jac_inputs, jac_outputs], justify="start", gap=2)
    return jac_inputs, jac_outputs


@app.cell
def _(gui, jac_inputs, jac_outputs, mo, topic, viz):
    _r = gui.run(topic.jacobians, inputs=jac_inputs.value, outputs=jac_outputs.value)
    gui.demo(
        topic.jacobians,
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
        note="A tall Jacobian (more outputs than inputs) needs fewer passes with `jacfwd`, a wide "
        "one with `jacrev`. The timings are single noisy calls; the pass counts are the argument.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.functional_modules, gui.facts(gui.run(topic.functional_modules)))


@app.cell
def _(mo):
    hess_hidden = mo.ui.slider(1, 6, value=3, label="hidden units", show_value=True)
    hess_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([hess_hidden, hess_seed], justify="start", gap=2)
    return hess_hidden, hess_seed


@app.cell
def _(gui, hess_hidden, hess_seed, mo, topic, viz):
    _r = gui.run(topic.mlp_hessian, hidden=hess_hidden.value, seed=hess_seed.value)
    _sizes = _r["parameter blocks (name: count)"]
    gui.demo(
        topic.mlp_hessian,
        mo.vstack(
            [
                gui.figure(
                    viz.autograd.signed_heatmap(
                        _r["hessian"],
                        title="Hessian of the loss; lines separate " + ", ".join(_sizes),
                        blocks=list(_sizes.values()),
                    )
                ),
                gui.facts({k: v for k, v in _r.items() if k != "hessian"}),
            ]
        ),
        note="The bottom-right cell is the output bias with itself: exactly 2, because the loss "
        "is quadratic in it.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.vmap_basics, gui.table(gui.run(topic.vmap_basics)))


@app.cell
def _(mo):
    randomness = mo.ui.dropdown(["error", "different", "same"], value="error", label="randomness")
    randomness
    return (randomness,)


@app.cell
def _(gui, randomness, topic):
    gui.demo(
        topic.vmap_randomness, gui.facts(gui.run(topic.vmap_randomness, mode=randomness.value))
    )


@app.cell
def _(mo):
    psg_batch = mo.ui.slider(2, 16, value=8, label="batch", show_value=True)
    psg_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([psg_batch, psg_seed], justify="start", gap=2)
    return psg_batch, psg_seed


@app.cell
def _(gui, mo, psg_batch, psg_seed, topic, viz):
    _r = gui.run(topic.per_sample_gradients, batch=psg_batch.value, seed=psg_seed.value)
    gui.demo(
        topic.per_sample_gradients,
        mo.vstack(
            [
                gui.figure(
                    viz.autograd.grouped_bars(
                        _r["norms"],
                        xlabel="sample",
                        ylabel="gradient norm",
                        title="per-sample gradient norms by three methods",
                    )
                ),
                gui.facts({k: v for k, v in _r.items() if k != "norms"}),
            ]
        ),
        note="Equal bar heights within a group mean the three methods agree. A few samples "
        "dominate the batch gradient, which is exactly what clipping per sample is for.",
    )


@app.cell
def _(mo):
    ens_members = mo.ui.slider(2, 7, value=5, label="members", show_value=True)
    ens_steps = mo.ui.slider(0, 400, step=50, value=200, label="training steps", show_value=True)
    ens_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([ens_members, ens_steps, ens_seed], justify="start", gap=2)
    return ens_members, ens_seed, ens_steps


@app.cell
def _(ens_members, ens_seed, ens_steps, gui, mo, topic, viz):
    _r = gui.run(
        topic.ensemble, members=ens_members.value, steps=ens_steps.value, seed=ens_seed.value
    )
    _skip = ("x", "predictions", "mean", "data")
    gui.demo(
        topic.ensemble,
        mo.vstack(
            [
                gui.figure(
                    viz.autograd.curves(
                        _r["x"],
                        {**_r["predictions"], "ensemble mean": _r["mean"]},
                        points={"training data": _r["data"]},
                        dashed=("ensemble mean",),
                        ylabel="prediction",
                        title="every member, trained and evaluated in one vmap call",
                    )
                ),
                gui.facts({k: v for k, v in _r.items() if k not in _skip}),
            ]
        ),
        note="The members agree where there is data and fan out beyond it (|x| > 3): that "
        "spread is the ensemble's estimate of its own uncertainty.",
    )


@app.cell
def _(mo):
    remove = mo.ui.dropdown(["mutations", "mutations_and_views"], value="mutations", label="remove")
    remove
    return (remove,)


@app.cell
def _(gui, mo, remove, topic):
    _r = gui.run(topic.functionalize_demo, remove=remove.value)
    gui.demo(
        topic.functionalize_demo,
        mo.vstack(
            [
                mo.md("**Traced program before**"),
                mo.plain_text(_r["before"]),
                mo.md("**After `functionalize`**"),
                mo.plain_text(_r["after"]),
                gui.facts({k: v for k, v in _r.items() if k not in ("before", "after")}),
            ]
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.batch_norm_under_vmap, gui.facts(gui.run(topic.batch_norm_under_vmap)))


@app.cell
def _(gui, mo, topic):
    _r = gui.run(topic.limits)
    gui.demo(
        topic.limits,
        mo.vstack(
            [gui.facts(_r["errors"]), gui.facts({k: v for k, v in _r.items() if k != "errors"})]
        ),
    )


@app.cell
def _(mo):
    patch = mo.ui.slider(1, 4, value=2, label="patch size", show_value=True)
    patch
    return (patch,)


@app.cell
def _(gui, patch, topic):
    gui.demo(
        topic.rearrange_demo,
        gui.table(gui.run(topic.rearrange_demo, patch=patch.value)),
        note="The images are 4 × 6. A patch size that divides neither side shows the error.",
    )


if __name__ == "__main__":
    app.run()
