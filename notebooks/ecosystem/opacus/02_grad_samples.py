import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="opacus/02 · Per-sample gradients")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.opacus import t02_grad_samples as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    ps_batch = mo.ui.slider(2, 64, value=16, label="batch", show_value=True)
    ps_batch
    return (ps_batch,)


@app.cell
def _(Unavailable, gui, mo, ps_batch, topic, viz):
    _p = gui.run(topic.per_sample_gradients, batch=ps_batch.value)
    if isinstance(_p, Unavailable):
        _out = _p
    else:
        _out = mo.vstack(
            [
                gui.table(_p["rows"]),
                gui.figure(
                    viz.eco_interpret.histogram(
                        {"per-sample gradient norm": _p["per-sample norms (hooks)"].tolist()},
                        bins=12,
                        xlabel="norm over all parameters",
                    )
                ),
                gui.facts({"grad_sample shapes": _p["grad_sample shapes"]}),
            ]
        )
    gui.demo(
        topic.per_sample_gradients,
        _out,
        note=(
            "All five agree to float precision. Timings are single runs on a shared machine "
            "(the first torch.func call also pays a one-time setup cost)."
        ),
    )


@app.cell
def _(mo):
    st_noise = mo.ui.slider(
        0.0, 4.0, step=0.25, value=1.0, label="noise_multiplier", show_value=True
    )
    st_clip = mo.ui.slider(0.1, 3.0, step=0.1, value=0.5, label="max_grad_norm", show_value=True)
    st_batch = mo.ui.slider(8, 256, step=8, value=64, label="batch", show_value=True)
    mo.hstack([st_noise, st_clip, st_batch], justify="start", gap=2)
    return st_batch, st_clip, st_noise


@app.cell
def _(Unavailable, gui, mo, st_batch, st_clip, st_noise, topic, viz):
    _s = gui.run(
        topic.dp_step,
        noise_multiplier=st_noise.value,
        max_grad_norm=st_clip.value,
        batch=st_batch.value,
    )
    if isinstance(_s, Unavailable):
        _out = _s
    else:
        _out = mo.vstack(
            [
                gui.figure(
                    viz.eco_interpret.histogram(
                        {
                            "before clipping": _s["per-sample norms"].tolist(),
                            "after clipping": _s["clipped norms"].tolist(),
                        },
                        bins=30,
                        xlabel="per-sample gradient norm",
                        vlines={"max_grad_norm": st_clip.value},
                    )
                ),
                gui.facts(
                    {k: v for k, v in _s.items() if k not in ("per-sample norms", "clipped norms")}
                ),
            ]
        )
    gui.demo(
        topic.dp_step,
        _out,
        note=(
            "A larger batch makes the summed signal grow with the batch while the noise stays "
            "the same: watch the cosine to the non-private gradient rise."
        ),
    )


@app.cell
def _(mo):
    pl_clip = mo.ui.slider(
        0.1, 3.0, step=0.1, value=0.5, label="total max_grad_norm", show_value=True
    )
    pl_clip
    return (pl_clip,)


@app.cell
def _(Unavailable, gui, mo, pl_clip, topic):
    _l = gui.run(topic.per_layer_clipping, max_grad_norm=pl_clip.value)
    gui.demo(
        topic.per_layer_clipping,
        _l
        if isinstance(_l, Unavailable)
        else mo.vstack(
            [gui.table(_l["rows"]), gui.facts({k: v for k, v in _l.items() if k != "rows"})]
        ),
        note="The middle layer's gradients are the largest and are clipped hardest.",
    )


@app.cell
def _(gui, mo):
    ac_quantile = mo.ui.slider(
        0.1, 0.9, step=0.1, value=0.5, label="target unclipped quantile", show_value=True
    )
    ac_steps = mo.ui.slider(50, 400, step=50, value=200, label="steps", show_value=True)
    ac_button = gui.run_button("Run")
    mo.hstack([ac_quantile, ac_steps, ac_button], justify="start", gap=2)
    return ac_button, ac_quantile, ac_steps


@app.cell
def _(Unavailable, ac_button, ac_quantile, ac_steps, gui, mo, topic, viz):
    if ac_button.value:
        _a = gui.run(
            topic.adaptive_clipping, target_quantile=ac_quantile.value, steps=ac_steps.value
        )
        if isinstance(_a, Unavailable):
            _out = _a
        else:
            _x = list(range(1, len(_a["clipping bound"]) + 1))
            _out = mo.vstack(
                [
                    gui.figure(
                        viz.eco_interpret.multi_line(
                            {
                                "clipping bound": _a["clipping bound"],
                                "norm at the target quantile": _a[
                                    "per-sample norm at the target quantile"
                                ],
                            },
                            x=_x,
                            xlabel="step",
                            logy=True,
                            markers=False,
                        )
                    ),
                    gui.figure(
                        viz.eco_interpret.multi_line(
                            {"share unclipped": _a["share unclipped"]},
                            x=_x,
                            xlabel="step",
                            markers=False,
                        )
                    ),
                    gui.facts(
                        {
                            "final bound": _a["final bound"],
                            "mean share unclipped over the last half": _a[
                                "mean share unclipped over the last half"
                            ],
                        }
                    ),
                ]
            )
    else:
        _out = mo.md("*Press **Run** to run this demo.*")
    gui.demo(
        topic.adaptive_clipping,
        _out,
        note="The bound follows the gradient norms down as the model converges.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.conv_by_hand, gui.facts(gui.run(topic.conv_by_hand)))


if __name__ == "__main__":
    app.run()
