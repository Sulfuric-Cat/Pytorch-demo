import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="tensordict/05 · tensordict.nn modules and distributions",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.tensordict import t05_nn as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    keys_batch = mo.ui.slider(1, 16, value=4, label="batch", show_value=True)
    keys_selected = mo.ui.dropdown(
        ["all", "hidden", "features.act", "value"], value="all", label="select_subsequence for"
    )
    mo.hstack([keys_batch, keys_selected], justify="start", gap=2)
    return keys_batch, keys_selected


@app.cell
def _(Unavailable, gui, keys_batch, keys_selected, mo, topic, viz):
    _k = gui.run(topic.modules_and_keys, batch=keys_batch.value, selected=keys_selected.value)
    _sub = f"select_subsequence(out_keys=['{keys_selected.value}'])"
    gui.demo(
        topic.modules_and_keys,
        _k
        if isinstance(_k, Unavailable)
        else mo.vstack(
            [
                mo.md("**The whole sequence**"),
                mo.mermaid(viz.eco_tensordict.keyflow_mermaid(_k["flow"])),
                *(
                    [mo.md(f"**{_sub}**"), mo.mermaid(viz.eco_tensordict.keyflow_mermaid(_k[_sub]))]
                    if _sub in _k
                    else []
                ),
                gui.facts({k: v for k, v in _k.items() if k not in ("flow", _sub)}),
            ]
        ),
        note="Rounded nodes are tensordict keys, boxes are modules.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.wrappers, gui.facts(gui.run(topic.wrappers)))


@app.cell
def _(mo):
    skip_pre = mo.ui.switch(value=True, label="'h' already in the input")
    skip_pre
    return (skip_pre,)


@app.cell
def _(gui, skip_pre, topic):
    gui.demo(
        topic.skipping,
        gui.facts(gui.run(topic.skipping, precomputed=skip_pre.value)),
        note="The head always runs: 'value' is never in the input.",
    )


@app.cell
def _(mo):
    inter_kind = mo.ui.dropdown(
        ["random", "mode", "mean", "median", "deterministic"],
        value="random",
        label="interaction type",
    )
    inter_n = mo.ui.slider(10, 2000, step=10, value=500, label="samples", show_value=True)
    inter_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([inter_kind, inter_n, inter_seed], justify="start", gap=2)
    return inter_kind, inter_n, inter_seed


@app.cell
def _(Unavailable, gui, inter_kind, inter_n, inter_seed, mo, topic, viz):
    _i = gui.run(
        topic.interaction, kind=inter_kind.value, samples=inter_n.value, seed=inter_seed.value
    )
    if isinstance(_i, Unavailable) or "error" in _i:
        _out = gui.facts(_i)
    else:
        _out = mo.vstack(
            [
                gui.figure(
                    viz.eco_tensordict.distribution_samples(
                        {f"action ({_i['interaction_type() inside']})": _i["action[:, 0]"]},
                        title="actions for one repeated observation",
                    )
                ),
                gui.facts({k: v for k, v in _i.items() if k != "action[:, 0]"}),
            ]
        )
    gui.demo(
        topic.interaction,
        _out,
        note="RANDOM gives a spread of actions; the other types give the same action every time.",
    )


@app.cell
def _(mo):
    dist_n = mo.ui.slider(100, 20000, step=100, value=2000, label="samples", show_value=True)
    dist_range = mo.ui.range_slider(-3.0, 3.0, step=0.1, value=[-0.5, 1.5], label="[a, b]")
    mo.hstack([dist_n, dist_range], justify="start", gap=2)
    return dist_n, dist_range


@app.cell
def _(Unavailable, dist_n, dist_range, gui, mo, topic, viz):
    _lo, _hi = dist_range.value
    _d = (
        gui.run(topic.distributions, samples=dist_n.value, low=_lo, high=_hi)
        if _hi > _lo
        else Unavailable("Choose a range with a < b.")
    )
    gui.demo(
        topic.distributions,
        _d
        if isinstance(_d, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_tensordict.distribution_samples(
                        {
                            "Normal(0, 1)": _d["normal samples"],
                            f"TruncatedNormal(0, 1, a={_lo:.1f}, b={_hi:.1f})": _d[
                                "TruncatedNormal samples"
                            ],
                        },
                        bins=60,
                    )
                ),
                gui.facts({k: v for k, v in _d.items() if not k.endswith("samples")}),
            ]
        ),
    )


@app.cell
def _(mo):
    comp_agg = mo.ui.switch(value=False, label="set_composite_lp_aggregate(True)")
    comp_batch = mo.ui.slider(1, 8, value=4, label="batch", show_value=True)
    mo.hstack([comp_agg, comp_batch], justify="start", gap=2)
    return comp_agg, comp_batch


@app.cell
def _(comp_agg, comp_batch, gui, topic):
    gui.demo(
        topic.composite,
        gui.facts(gui.run(topic.composite, aggregate=comp_agg.value, batch=comp_batch.value)),
    )


@app.cell
def _(gui, mo):
    fit_steps = mo.ui.slider(50, 2000, step=50, value=400, label="steps", show_value=True)
    fit_hidden = mo.ui.slider(4, 128, step=4, value=32, label="hidden units", show_value=True)
    fit_lr = mo.ui.dropdown(["0.001", "0.003", "0.01", "0.03"], value="0.01", label="lr")
    fit_n = mo.ui.slider(32, 2048, step=32, value=256, label="data points", show_value=True)
    fit_tb = mo.ui.switch(value=False, label="log to TensorBoard")
    fit_button = gui.run_button("Train")
    mo.hstack([fit_steps, fit_hidden, fit_lr, fit_n, fit_tb, fit_button], justify="start", gap=2)
    return fit_button, fit_hidden, fit_lr, fit_n, fit_steps, fit_tb


@app.cell
def _(
    fit_button,
    fit_hidden,
    fit_lr,
    fit_n,
    fit_steps,
    fit_tb,
    gui,
    mo,
    topic,
    viz,
):
    def _render(records):
        from torch_tour.training import history

        _h = history(records)
        _bands = [r.band for r in records if r.band is not None]
        _curves = gui.figure(
            viz.line_chart(
                {"training NLL": _h["loss"], "NLL of the true model": _h["NLL of the true model"]},
                ylabel="negative log-likelihood",
            )
        )
        if not _bands:
            return _curves
        _b = _bands[-1]
        return mo.vstack(
            [
                gui.figure(
                    viz.eco_tensordict.gaussian_band(
                        _b["x"],
                        _b["loc"],
                        _b["scale"],
                        _b["data_x"],
                        _b["data_y"],
                        _b["true_scale"],
                        title=f"after {len(records)} steps",
                    )
                ),
                _curves,
            ]
        )

    if fit_button.value:
        from torch_tour.tb import make_writer

        _writer = make_writer("tensordict/05") if fit_tb.value else None
        _records = gui.live(
            gui.run(
                topic.train_gaussian,
                steps=fit_steps.value,
                n=fit_n.value,
                hidden=fit_hidden.value,
                lr=float(fit_lr.value),
                writer=_writer,
            ),
            _render,
            every=25,
            title="Maximizing the likelihood",
        )
        if _writer is not None:
            _writer.close()
        _out = _render(_records)
    else:
        _out = mo.md("*Press the button to train.*")
    gui.demo(
        topic.train_gaussian,
        _out,
        note=(
            "The band should widen where the data is noisy (large |x|) and narrow near 0; "
            "the bottom panel compares the learned std with the true one."
        ),
    )


if __name__ == "__main__":
    app.run()
