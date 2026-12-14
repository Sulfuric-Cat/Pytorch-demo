import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="core/08 · Probability distributions")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t08_distributions as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(Unavailable, gui, mo, viz):
    def gallery_view(result, columns):
        """Figure of a gallery plus a folded table with the facts of each distribution."""
        if isinstance(result, Unavailable):
            return result
        _rows = [{"distribution": _name, **_rec["info"]} for _name, _rec in result.items()]
        return mo.vstack(
            [
                gui.figure(viz.numerics.distribution_grid(result, columns=columns)),
                mo.accordion({"Parameters, shapes and moments": gui.table(_rows, page_size=30)}),
            ]
        )

    return (gallery_view,)


@app.cell
def _(mo):
    gallery_n = mo.ui.slider(
        200, 10000, step=200, value=2000, label="samples per panel", show_value=True
    )
    gallery_seed = mo.ui.number(0, 9999, value=0, label="seed")
    mo.hstack([gallery_n, gallery_seed], justify="start", gap=2)
    return gallery_n, gallery_seed


@app.cell
def _(gallery_n, gallery_seed, gallery_view, gui, topic):
    gui.demo(
        topic.continuous_gallery,
        gallery_view(
            gui.run(topic.continuous_gallery, n=gallery_n.value, seed=gallery_seed.value), 4
        ),
        note="Line: `exp(log_prob(x))`. Bars: histogram of `sample()`. They must agree.",
    )


@app.cell
def _(gallery_n, gallery_seed, gallery_view, gui, topic):
    gui.demo(
        topic.discrete_gallery,
        gallery_view(
            gui.run(topic.discrete_gallery, n=gallery_n.value, seed=gallery_seed.value), 3
        ),
        note="Bars: probability mass from `log_prob`. Dots: how often each value was sampled.",
    )


@app.cell
def _(gallery_n, gallery_seed, gallery_view, gui, topic):
    gui.demo(
        topic.multivariate_gallery,
        gallery_view(
            gui.run(
                topic.multivariate_gallery, n=min(gallery_n.value, 3000), seed=gallery_seed.value
            ),
            4,
        ),
        note="Scatter panels show two coordinates of each sample; bar panels compare `dist.mean` (bars) with the sample mean (dots).",
    )


@app.cell
def _(mo):
    family = mo.ui.dropdown(
        ["Normal", "Laplace", "Cauchy", "Gumbel", "LogNormal"], value="Normal", label="family"
    )
    family_loc = mo.ui.slider(-2.0, 2.0, step=0.25, value=0.0, label="loc", show_value=True)
    family_scale = mo.ui.slider(0.25, 3.0, step=0.25, value=1.0, label="scale", show_value=True)
    mo.hstack([family, family_loc, family_scale], justify="start", gap=2)
    return family, family_loc, family_scale


@app.cell
def _(Unavailable, family, family_loc, family_scale, gui, mo, topic, viz):
    _r = gui.run(
        topic.distribution_methods,
        family=family.value,
        loc=family_loc.value,
        scale=family_scale.value,
    )
    if isinstance(_r, Unavailable):
        _out = _r
    else:
        _out = mo.vstack(
            [
                gui.figure(
                    viz.numerics.curve_panels(
                        {
                            "pdf = exp(log_prob(x))": {
                                "pdf": (_r["x"], _r["pdf = exp(log_prob(x))"])
                            },
                            "cdf(x)": {"cdf": (_r["x"], _r["cdf(x)"])},
                            "icdf(p)": {"icdf": (_r["p"], _r["icdf(p)"])},
                        },
                        panel_width=2.9,
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        )
    gui.demo(
        topic.distribution_methods,
        _out,
        note="Pick Cauchy to see moments that do not exist (`nan`, `inf`).",
    )


@app.cell
def _(mo):
    rs_mu = mo.ui.slider(-2.0, 3.0, step=0.5, value=1.0, label="mu", show_value=True)
    rs_sigma = mo.ui.slider(0.5, 3.0, step=0.5, value=1.0, label="sigma", show_value=True)
    rs_n = mo.ui.slider(10, 1000, step=10, value=100, label="samples per estimate", show_value=True)
    mo.hstack([rs_mu, rs_sigma, rs_n], justify="start", gap=2)
    return rs_mu, rs_n, rs_sigma


@app.cell
def _(Unavailable, gui, mo, rs_mu, rs_n, rs_sigma, topic, viz):
    _r = gui.run(topic.sample_vs_rsample, mu=rs_mu.value, sigma=rs_sigma.value, n=rs_n.value)
    if isinstance(_r, Unavailable):
        _out = _r
    else:
        _out = mo.vstack(
            [
                gui.figure(
                    viz.numerics.overlaid_histograms(
                        _r["estimates"],
                        vline=_r["facts"]["exact gradient 2 * mu"],
                        vline_label="exact gradient",
                        xlabel="estimate of d/dmu E[x²]",
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        )
    gui.demo(
        topic.sample_vs_rsample,
        _out,
        note="Both estimators are centred on the exact value; the pathwise one from `rsample` is much narrower.",
    )


@app.cell
def _(mo):
    shape_batch = mo.ui.slider(1, 5, value=3, label="b (batch)", show_value=True)
    shape_event = mo.ui.slider(2, 5, value=2, label="e (event)", show_value=True)
    mo.hstack([shape_batch, shape_event], justify="start", gap=2)
    return shape_batch, shape_event


@app.cell
def _(gui, shape_batch, shape_event, topic):
    gui.demo(
        topic.shapes,
        gui.table(gui.run(topic.shapes, batch=shape_batch.value, event=shape_event.value)),
        note="The sample shape is always the same; what changes is how many numbers `log_prob` returns.",
    )


@app.cell
def _(Unavailable, gui, mo, topic, viz):
    _r = gui.run(topic.kl_matrix)
    if isinstance(_r, Unavailable):
        _out = _r
    else:
        _out = mo.vstack(
            [
                gui.figure(
                    viz.numerics.annotated_matrix(
                        _r["matrix"], _r["names"], _r["names"], title="KL(row ‖ column) in nats"
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        )
    gui.demo(
        topic.kl_matrix,
        _out,
        note="∞: the row distribution has mass where the column distribution has none. n/a: no closed form is registered.",
    )


@app.cell
def _(mo):
    kl_scale = mo.ui.slider(0.25, 3.0, step=0.25, value=1.0, label="scale of p", show_value=True)
    kl_rate = mo.ui.slider(0.25, 3.0, step=0.25, value=1.5, label="rate of q", show_value=True)
    mo.hstack([kl_scale, kl_rate], justify="start", gap=2)
    return kl_rate, kl_scale


@app.cell
def _(gui, kl_rate, kl_scale, topic):
    gui.demo(
        topic.custom_kl,
        gui.facts(gui.run(topic.custom_kl, scale=kl_scale.value, rate=kl_rate.value)),
    )


@app.cell
def _(mo):
    affine_shift = mo.ui.slider(-2.0, 2.0, step=0.5, value=0.0, label="shift", show_value=True)
    affine_stretch = mo.ui.slider(0.5, 3.0, step=0.5, value=2.0, label="stretch", show_value=True)
    mo.hstack([affine_shift, affine_stretch], justify="start", gap=2)
    return affine_shift, affine_stretch


@app.cell
def _(Unavailable, affine_shift, affine_stretch, gui, mo, topic, viz):
    _r = gui.run(topic.scalar_transforms, shift=affine_shift.value, stretch=affine_stretch.value)
    if isinstance(_r, Unavailable):
        _out = _r
    else:
        _out = mo.vstack(
            [
                gui.figure(
                    viz.numerics.curve_panels(
                        {
                            _k: {
                                "y = t(x)": (_v["x"], _v["y"]),
                                "log|dy/dx|": (_v["x"], _v["log|dy/dx|"]),
                            }
                            for _k, _v in _r["curves"].items()
                        },
                        columns=3,
                        ylims={_k: (-6, 8) for _k in _r["curves"]},
                        panel_width=3.1,
                        panel_height=2.1,
                        legend="first",
                    )
                ),
                gui.table(_r["rows"]),
            ]
        )
    gui.demo(
        topic.scalar_transforms,
        _out,
        note="Solid: the transform. Dashed: `log_abs_det_jacobian`, the log of the slope. The sliders set the AffineTransform.",
    )


@app.cell
def _(mo):
    structured_seed = mo.ui.number(0, 9999, value=0, label="seed of the input")
    structured_seed
    return (structured_seed,)


@app.cell
def _(gui, structured_seed, topic):
    gui.demo(
        topic.structured_transforms,
        gui.table(gui.run(topic.structured_transforms, seed=structured_seed.value)),
    )


@app.cell
def _(mo):
    td_loc = mo.ui.slider(-1.0, 1.0, step=0.25, value=0.0, label="loc", show_value=True)
    td_scale = mo.ui.slider(0.25, 2.0, step=0.25, value=0.5, label="scale", show_value=True)
    mo.hstack([td_loc, td_scale], justify="start", gap=2)
    return td_loc, td_scale


@app.cell
def _(Unavailable, gui, mo, td_loc, td_scale, topic, viz):
    _r = gui.run(topic.transformed_distribution, loc=td_loc.value, scale=td_scale.value)
    if isinstance(_r, Unavailable):
        _out = _r
    else:
        _c = {_k: (_v["x"], _v["y"]) for _k, _v in _r["curves"].items()}
        _names = list(_c)
        _out = mo.vstack(
            [
                gui.figure(
                    viz.numerics.curve_panels(
                        {
                            "exp of a normal": {_k: _c[_k] for _k in _names[:2]},
                            _names[2]: {"density": _c[_names[2]]},
                            _names[3]: {"density": _c[_names[3]]},
                        },
                        panel_width=2.9,
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        )
    gui.demo(
        topic.transformed_distribution,
        _out,
        note="In the first panel the two curves lie on top of each other: the transformed normal *is* the log-normal. Raise `scale` above 1 and tanh(Normal) becomes two-peaked.",
    )


@app.cell
def _(Unavailable, gui, mo, topic):
    _r = gui.run(topic.constraints_and_registry)
    gui.demo(
        topic.constraints_and_registry,
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack([gui.table(_r["rows"], page_size=25), gui.facts(_r["facts"])]),
        note="A dash means that nothing is registered for that constraint.",
    )


@app.cell
def _(mo):
    mix_weight = mo.ui.slider(
        0.05, 0.95, step=0.05, value=0.3, label="weight of component 0", show_value=True
    )
    mix_separation = mo.ui.slider(
        0.0, 6.0, step=0.5, value=3.0, label="separation", show_value=True
    )
    mo.hstack([mix_weight, mix_separation], justify="start", gap=2)
    return mix_separation, mix_weight


@app.cell
def _(Unavailable, gui, mix_separation, mix_weight, mo, topic, viz):
    _r = gui.run(topic.mixture, weight=mix_weight.value, separation=mix_separation.value)
    if isinstance(_r, Unavailable):
        _out = _r
    else:
        _title = "MixtureSameFamily(Categorical, Normal)"
        _out = mo.vstack(
            [
                gui.figure(
                    viz.numerics.curve_panels(
                        {_title: {_k: (_r["x"], _v) for _k, _v in _r["curves"].items()}},
                        histograms={_title: _r["samples"]},
                        panel_width=6.0,
                        panel_height=3.2,
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        )
    gui.demo(topic.mixture, _out)


@app.cell
def _(gui, topic):
    gui.demo(
        topic.validate_args,
        gui.facts(gui.run(topic.validate_args)),
        note="The last unchecked row is the dangerous one: a finite log-probability for an impossible value.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.probs_and_logits, gui.facts(gui.run(topic.probs_and_logits)))


@app.cell
def _(gui, mo):
    fit_steps = mo.ui.slider(50, 1000, step=50, value=300, label="steps", show_value=True)
    fit_lr = mo.ui.dropdown(["0.01", "0.05", "0.2"], value="0.05", label="learning rate")
    fit_n = mo.ui.slider(50, 5000, step=50, value=500, label="data points", show_value=True)
    fit_tensorboard = mo.ui.switch(value=False, label="log to TensorBoard")
    fit_button = gui.run_button("Fit")
    mo.hstack([fit_steps, fit_lr, fit_n, fit_tensorboard, fit_button], justify="start", gap=2)
    return fit_button, fit_lr, fit_n, fit_steps, fit_tensorboard


@app.cell
def _(
    fit_button,
    fit_lr,
    fit_n,
    fit_steps,
    fit_tensorboard,
    gui,
    mo,
    topic,
    viz,
):
    def _render(records):
        from torch_tour.training import history

        _h = history(records)
        return gui.figure(
            viz.numerics.curve_panels(
                {
                    "negative mean log-likelihood": {"loss": (_h["step"], _h["loss"])},
                    "parameter estimates": {
                        "concentration": (_h["step"], _h["concentration"]),
                        "rate": (_h["step"], _h["rate"]),
                    },
                },
                hlines={"parameter estimates": {"true concentration": 3.0, "true rate": 2.0}},
                xlabels={"negative mean log-likelihood": "step", "parameter estimates": "step"},
            )
        )

    if fit_button.value:
        from torch_tour.tb import make_writer

        _writer = make_writer("core/08") if fit_tensorboard.value else None
        # The curves are redrawn while the optimizer runs, then shown next to the code.
        _records = gui.live(
            gui.run(
                topic.fit_by_maximum_likelihood,
                steps=fit_steps.value,
                lr=float(fit_lr.value),
                n=fit_n.value,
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
        _out = mo.md("*Press the button to fit the two parameters.*")
    gui.demo(
        topic.fit_by_maximum_likelihood,
        _out,
        note=(
            "The estimates settle on the maximum-likelihood values for the sampled data, "
            "which approach the true parameters (dotted) as the number of data points grows."
        ),
    )


if __name__ == "__main__":
    app.run()
