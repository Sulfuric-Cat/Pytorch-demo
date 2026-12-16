import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="torchrec/03 · Models and training")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, tb, training, viz
    from torch_tour.ecosystem.torchrec import t03_models as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, tb, topic, training, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    rd_batch = mo.ui.slider(1, 8, value=4, label="batch_size", show_value=True)
    rd_ids = mo.ui.slider(1, 5, value=3, label="ids_per_feature", show_value=True)
    rd_seed = mo.ui.number(0, 99, value=0, label="manual_seed")
    mo.hstack([rd_batch, rd_ids, rd_seed], justify="start", gap=2)
    return rd_batch, rd_ids, rd_seed


@app.cell
def _(Unavailable, gui, mo, rd_batch, rd_ids, rd_seed, topic):
    _r = gui.run(
        topic.random_rec_dataset,
        batch_size=rd_batch.value,
        ids_per_feature=rd_ids.value,
        seed=rd_seed.value,
    )
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.tensor(_r["dense_features"], "batch.dense_features"),
                gui.facts(
                    {_k: [_v.tolist() for _v in _b] for _k, _b in _r["sparse_features"].items()}
                ),
                gui.tensor(_r["labels"], "batch.labels"),
                gui.facts(_r["facts"]),
            ]
        )
    )
    gui.demo(
        topic.random_rec_dataset,
        _out,
        note="Labels are coin flips with no relation to the features (correlation near 0), so a model trained on this data can only memorise the 10 cached batches. The training demo below uses clicks generated from hidden user and item vectors instead.",
    )


@app.cell
def _(mo, topic):
    an_kind = mo.ui.dropdown(list(topic.MODELS), value="DLRM", label="model")
    an_kind
    return (an_kind,)


@app.cell
def _(Unavailable, an_kind, gui, mo, topic, viz):
    _r = gui.run(topic.model_anatomy, kind=an_kind.value)
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                mo.mermaid(viz.eco_rec.dlrm_mermaid(_r["stages"], _r["types"], _r["parameters"])),
                gui.facts(_r["facts"]),
            ]
        )
    )
    gui.demo(
        topic.model_anatomy,
        _out,
        note="Batch of 8, three sparse features (user, item, history) of dimension 4 and four dense features. DLRM's interaction has no parameters: it is the dense vector plus every pairwise dot product. SimpleDeepFMNN returns probabilities, the DLRMs return logits, so they need different losses.",
    )


@app.cell
def _(mo):
    ro_rows = mo.ui.slider(100, 10000, step=100, value=1000, label="rows", show_value=True)
    ro_dim = mo.ui.slider(4, 256, step=4, value=64, label="embedding_dim", show_value=True)
    mo.hstack([ro_rows, ro_dim], justify="start", gap=2)
    return ro_dim, ro_rows


@app.cell
def _(Unavailable, gui, mo, ro_dim, ro_rows, topic, viz):
    _r = gui.run(topic.rowwise_optimizer, rows=ro_rows.value, dim=ro_dim.value)
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(
                        _r["state bytes"],
                        ylabel="bytes",
                        title="optimizer state of one table",
                        logy=True,
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        )
    )
    gui.demo(
        topic.rowwise_optimizer,
        _out,
        note="The state shrinks by a factor of embedding_dim (log scale). CombinedOptimizer prefixes every state key with the name of its sub-optimizer.",
    )


@app.cell
def _(mo):
    wu_warm = mo.ui.slider(1, 50, value=20, label="warm-up iterations", show_value=True)
    wu_total = mo.ui.slider(60, 200, step=10, value=100, label="end of stage 2", show_value=True)
    mo.hstack([wu_warm, wu_total], justify="start", gap=2)
    return wu_total, wu_warm


@app.cell
def _(Unavailable, gui, mo, topic, viz, wu_total, wu_warm):
    _r = gui.run(topic.warmup_schedules, warmup_iters=wu_warm.value, total_iters=wu_total.value)
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.eco_rec.lr_schedules(_r["curves"], wu_warm.value, wu_total.value)),
                gui.facts(_r["facts"]),
            ]
        )
    )
    gui.demo(
        topic.warmup_schedules,
        _out,
        note="Watch the jumps at the end of the warm-up: stage 2 evaluates its formula at the global step (for example 1/√step for inv_sqrt), not at 0. After stage 2 every curve returns to the full rate.",
    )


@app.cell
def _(mo):
    gc_mode = mo.ui.dropdown(["NORM", "VALUE"], value="NORM", label="clipping")
    gc_max = mo.ui.slider(0.1, 5.0, step=0.1, value=1.0, label="max_gradient", show_value=True)
    mo.hstack([gc_mode, gc_max], justify="start", gap=2)
    return gc_max, gc_mode


@app.cell
def _(Unavailable, gc_max, gc_mode, gui, mo, topic, viz):
    _r = gui.run(topic.gradient_clipping, max_gradient=gc_max.value, mode=gc_mode.value)
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.line_chart(
                        {
                            "raw gradient": _r["raw"].tolist(),
                            "applied step": _r["applied"].tolist(),
                        },
                        xlabel="element",
                        title="gradient before and after clipping",
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        )
    )
    gui.demo(
        topic.gradient_clipping,
        _out,
        note="NORM shrinks the whole vector and keeps its direction (cosine 1). VALUE clips each element separately, which changes the direction.",
    )


@app.cell
def _(gui, mo, topic):
    tr_kind = mo.ui.dropdown(list(topic.MODELS), value="DLRM", label="model")
    tr_steps = mo.ui.slider(50, 1500, step=50, value=500, label="steps", show_value=True)
    tr_lr = mo.ui.dropdown(
        {"0.003": 0.003, "0.01": 0.01, "0.03": 0.03}, value="0.01", label="dense lr"
    )
    tr_clip = mo.ui.slider(0.5, 10.0, step=0.5, value=5.0, label="clip norm", show_value=True)
    tr_log = mo.ui.switch(value=False, label="log to TensorBoard")
    # Training takes a few seconds, so it waits for the button.
    tr_button = gui.run_button("Train")
    mo.hstack([tr_kind, tr_steps, tr_lr, tr_clip, tr_log, tr_button], justify="start", gap=2)
    return tr_button, tr_clip, tr_kind, tr_log, tr_lr, tr_steps


@app.cell
def _(
    gui,
    mo,
    tb,
    topic,
    tr_button,
    tr_clip,
    tr_kind,
    tr_log,
    tr_lr,
    tr_steps,
    training,
    viz,
):
    def _train():
        _writer = tb.make_writer(topic.TOPIC.id) if tr_log.value else None
        _result = {}
        _steps = topic.train_click_model(
            kind=tr_kind.value,
            steps=tr_steps.value,
            lr=tr_lr.value,
            clip=tr_clip.value,
            writer=_writer,
            result=_result,
        )

        def _render(records):
            _h = training.history(records)
            return mo.vstack(
                [
                    gui.figure(
                        viz.eco_rec.training_curves(
                            _h["loss"], _h["eval_auc"], _h["oracle_auc"][0], title=tr_kind.value
                        )
                    ),
                    gui.figure(
                        viz.line_chart(
                            {"dense learning rate": _h["lr"]},
                            title="warm-up of the dense optimizer",
                        )
                    ),
                ]
            )

        _records = gui.live(_steps, _render, every=25, title=f"Training {tr_kind.value}")
        if _writer is not None:
            _writer.close()
        if not _records:
            return mo.md("*No steps were run.*")
        return mo.vstack([_render(_records), gui.facts(_result)])

    _out = _train() if tr_button.value else mo.md("*Press **Train** to run this demo.*")
    gui.demo(
        topic.train_click_model,
        _out,
        note="Every step draws a fresh batch of 256 synthetic clicks. The dashed line is the AUC of the true click probabilities on the held-out set: no model can beat it. DLRM's dot products match how the clicks were generated and get close; compare the other models at the same number of steps.",
    )


if __name__ == "__main__":
    app.run()
