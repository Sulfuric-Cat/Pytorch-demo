import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/24 · Loss and distance functions",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t24_losses as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo, topic):
    lg_group = mo.ui.dropdown(list(topic.GROUPS), value="regression", label="group")
    lg_group
    return (lg_group,)


@app.cell
def _(Unavailable, gui, lg_group, mo, topic, viz):
    _r = gui.run(topic.loss_gallery, group=lg_group.value)
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.nn.loss_grid(_r["panels"], _r["x"], _r["xlabels"])),
                mo.accordion({"Formula checks": gui.table(_r["checks"], page_size=30)}),
            ]
        )
    )
    gui.demo(
        topic.loss_gallery,
        _out,
        note="Every curve is computed with the loss class, one point at a time; the table compares it with the closed-form formula written in the code. Compare the shapes: quadratic (MSE) against linear (L1) tails, hinges that stop at a margin, log-losses that explode near a confident mistake.",
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.reductions,
        gui.facts(gui.run(topic.reductions)),
        note="The last two rows of CE are the pitfall: with class weights or ignored targets, 'mean' is a weighted average. The weighted functional losses are not consistent with each other in this release.",
    )


@app.cell
def _(mo):
    ce_smooth = mo.ui.slider(
        0.0, 0.5, step=0.05, value=0.1, label="label_smoothing", show_value=True
    )
    ce_smooth
    return (ce_smooth,)


@app.cell
def _(ce_smooth, gui, topic):
    gui.demo(
        topic.cross_entropy_options,
        gui.facts(gui.run(topic.cross_entropy_options, label_smoothing=ce_smooth.value)),
        note="Label smoothing is exactly cross entropy against a softened one-hot target. The last three rows show the softmax-before-CE mistake.",
    )


@app.cell
def _(mo):
    bce_limit = mo.ui.slider(10, 120, step=10, value=30, label="logit range ±", show_value=True)
    bce_limit
    return (bce_limit,)


@app.cell
def _(Unavailable, bce_limit, gui, mo, topic, viz):
    _r = gui.run(topic.bce_stability, limit=float(bce_limit.value))
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.nn.curve_grid(
                        {"loss (target 0)": _r["loss"], "d loss / d logit": _r["gradient"]},
                        _r["x"],
                        columns=2,
                        xlabel="logit",
                        panel_size=(4.2, 3.0),
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        )
    )
    gui.demo(
        topic.bce_stability,
        _out,
        note="Past the point where float32 sigmoid rounds to 1, the split version jumps to the clamp value 100 and its gradient drops to 0.",
    )


@app.cell
def _(mo):
    rr_out = mo.ui.slider(
        0.0, 0.4, step=0.05, value=0.15, label="outlier fraction", show_value=True
    )
    rr_delta = mo.ui.slider(0.25, 4.0, step=0.25, value=1.0, label="delta / beta", show_value=True)
    rr_seed = mo.ui.number(0, 99, value=0, label="seed")
    mo.hstack([rr_out, rr_delta, rr_seed], justify="start", gap=2)
    return rr_delta, rr_out, rr_seed


@app.cell
def _(Unavailable, gui, mo, rr_delta, rr_out, rr_seed, topic, viz):
    _r = gui.run(
        topic.robust_regression, outliers=rr_out.value, delta=rr_delta.value, seed=rr_seed.value
    )
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.nn.scatter_with_fits(
                        _r["x"], _r["y"], _r["fits"], _r["grid"], highlight=_r["outliers"]
                    )
                ),
                gui.facts(
                    {
                        _n: _v
                        for _n, _v in _r.items()
                        if _n not in ("x", "y", "outliers", "grid", "fits")
                    }
                ),
            ]
        )
    )
    gui.demo(
        topic.robust_regression,
        _out,
        note="The crosses are outliers. MSE is pulled up towards them; L1, Huber and SmoothL1 stay near the true line (Huber and SmoothL1 coincide).",
    )


@app.cell
def _(mo):
    ctc_frames = mo.ui.slider(2, 7, value=5, label="frames", show_value=True)
    ctc_target = mo.ui.dropdown(["a", "ab", "ba", "aa", "abb"], value="ab", label="target")
    ctc_seed = mo.ui.number(0, 99, value=0, label="seed")
    mo.hstack([ctc_frames, ctc_target, ctc_seed], justify="start", gap=2)
    return ctc_frames, ctc_seed, ctc_target


@app.cell
def _(Unavailable, ctc_frames, ctc_seed, ctc_target, gui, mo, topic, viz):
    _r = gui.run(
        topic.ctc_example, frames=ctc_frames.value, target=ctc_target.value, seed=ctc_seed.value
    )
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.nn.matrix_grid(
                        {
                            "per-frame probabilities (row = frame; columns _, a, b)": _r[
                                "per-frame probabilities (frame x [_, a, b])"
                            ]
                        },
                        cell=0.6,
                    )
                ),
                gui.facts(_r["facts"]),
                gui.table(_r["paths"]),
            ]
        )
    )
    gui.demo(
        topic.ctc_example,
        _out,
        note="The table lists the most likely paths that collapse to the target. A repeated letter (`aa`) needs a blank between its copies, so it needs more frames.",
    )


@app.cell
def _(mo):
    lce_classes = mo.ui.dropdown(["1024", "4096", "16384"], value="4096", label="num_classes")
    lce_chunk = mo.ui.dropdown(["8", "32", "128", "256"], value="32", label="batch_chunk_size")
    mo.hstack([lce_classes, lce_chunk], justify="start", gap=2)
    return lce_chunk, lce_classes


@app.cell
def _(gui, lce_chunk, lce_classes, topic):
    gui.demo(
        topic.linear_cross_entropy,
        gui.facts(
            gui.run(
                topic.linear_cross_entropy,
                num_classes=int(lce_classes.value),
                batch_chunk_size=int(lce_chunk.value),
            )
        ),
        note="Same loss and gradients; what changes is the largest temporary tensor. The sizes are float32 arithmetic for this batch, not a measurement.",
    )


@app.cell
def _(mo):
    al_classes = mo.ui.slider(100, 5000, step=100, value=1000, label="n_classes", show_value=True)
    al_c1 = mo.ui.slider(10, 90, step=10, value=50, label="first cutoff", show_value=True)
    mo.hstack([al_classes, al_c1], justify="start", gap=2)
    return al_c1, al_classes


@app.cell
def _(al_c1, al_classes, gui, topic):
    gui.demo(
        topic.adaptive_log_softmax,
        gui.facts(
            gui.run(
                topic.adaptive_log_softmax,
                n_classes=al_classes.value,
                cutoff_1=al_c1.value,
                cutoff_2=al_classes.value // 3,
            )
        ),
        note="The second cutoff is set to a third of the classes. Compare the parameter counts.",
    )


@app.cell
def _(mo):
    ds_p = mo.ui.slider(1.0, 4.0, step=0.5, value=2.0, label="p (norm)", show_value=True)
    ds_p
    return (ds_p,)


@app.cell
def _(Unavailable, ds_p, gui, mo, topic, viz):
    _r = gui.run(topic.distances, p=ds_p.value)
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.nn.matrix_grid(
                        {"cosine similarity, all pairs of 6 vectors": _r["similarity matrix"]},
                        diverging=True,
                        cell=0.55,
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        )
    )
    gui.demo(topic.distances, _out, note="The diagonal is 1: every vector is parallel to itself.")


@app.cell
def _(gui, topic):
    gui.demo(
        topic.functional_forms,
        gui.table(gui.run(topic.functional_forms), page_size=25),
        note="One row per functional loss, each compared with its module on the same inputs.",
    )


if __name__ == "__main__":
    app.run()
