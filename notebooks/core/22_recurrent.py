import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/22 · Recurrent layers, embeddings and sequences",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, tb, training, viz
    from torch_tour.core import t22_recurrent as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, tb, topic, training, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    sh_kind = mo.ui.dropdown(["RNN", "LSTM", "GRU"], value="LSTM", label="layer")
    sh_layers = mo.ui.slider(1, 3, value=2, label="num_layers", show_value=True)
    sh_bidir = mo.ui.switch(value=True, label="bidirectional")
    sh_batch_first = mo.ui.switch(value=True, label="batch_first")
    sh_proj = mo.ui.slider(0, 5, value=0, label="proj_size (LSTM only, 0 = off)", show_value=True)
    mo.hstack([sh_kind, sh_layers, sh_bidir, sh_batch_first, sh_proj], justify="start", gap=2)
    return sh_batch_first, sh_bidir, sh_kind, sh_layers, sh_proj


@app.cell
def _(
    Unavailable,
    gui,
    mo,
    sh_batch_first,
    sh_bidir,
    sh_kind,
    sh_layers,
    sh_proj,
    topic,
):
    _r = gui.run(
        topic.rnn_shapes,
        kind=sh_kind.value,
        num_layers=sh_layers.value,
        bidirectional=sh_bidir.value,
        batch_first=sh_batch_first.value,
        proj_size=sh_proj.value,
    )
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.facts(_r["facts"]),
                mo.accordion({"Parameter names and shapes": gui.facts(_r["parameters"])}),
            ]
        )
    )
    gui.demo(
        topic.rnn_shapes,
        _out,
        note="Batch 3, 5 time steps, 4 input features, hidden size 6. Flip `batch_first` and watch which shapes change (input, output) and which do not (h_n, c_n). With `proj_size` the LSTM's hidden state shrinks while its cell state keeps the full size.",
    )


@app.cell
def _(mo):
    cu_kind = mo.ui.dropdown(["RNN", "LSTM", "GRU"], value="GRU", label="cell")
    cu_steps = mo.ui.slider(1, 20, value=6, label="time steps", show_value=True)
    mo.hstack([cu_kind, cu_steps], justify="start", gap=2)
    return cu_kind, cu_steps


@app.cell
def _(cu_kind, cu_steps, gui, topic):
    gui.demo(
        topic.cell_unrolled,
        gui.facts(gui.run(topic.cell_unrolled, kind=cu_kind.value, steps=cu_steps.value)),
        note="Three computations of the same thing: the layer, a loop over its cell, and the equations written with matrix products.",
    )


@app.cell
def _(mo):
    ht_kind = mo.ui.dropdown(["RNN", "LSTM", "GRU"], value="GRU", label="layer")
    ht_hidden = mo.ui.slider(4, 32, value=12, label="hidden units", show_value=True)
    ht_seed = mo.ui.number(0, 99, value=0, label="seed (random weights)")
    mo.hstack([ht_kind, ht_hidden, ht_seed], justify="start", gap=2)
    return ht_hidden, ht_kind, ht_seed


@app.cell
def _(Unavailable, gui, ht_hidden, ht_kind, ht_seed, mo, topic, viz):
    _h = gui.run(
        topic.hidden_trajectory, kind=ht_kind.value, hidden_size=ht_hidden.value, seed=ht_seed.value
    )
    _out = (
        _h
        if isinstance(_h, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.nn.state_trajectory(
                        _h["input"],
                        {_n: _h[_n] for _n in ("hidden state", "cell state") if _n in _h},
                    )
                ),
                gui.facts(
                    {
                        _n: _v
                        for _n, _v in _h.items()
                        if _n not in ("input", "hidden state", "cell state")
                    }
                ),
            ]
        )
    )
    gui.demo(
        topic.hidden_trajectory,
        _out,
        note="Top: the input (a pulse, silence, then a sine). Below: every hidden unit over time (red positive, blue negative). After the pulse some units return to rest at once and others fade slowly: that fading trace is the layer's memory.",
    )


@app.cell
def _(mo):
    pk_lengths = mo.ui.dropdown(
        {
            "2, 5, 3": (2, 5, 3),
            "5, 3, 2 (sorted)": (5, 3, 2),
            "1, 4, 4, 2": (1, 4, 4, 2),
            "3, 3, 3": (3, 3, 3),
        },
        value="2, 5, 3",
        label="sequence lengths",
    )
    pk_value = mo.ui.slider(-1.0, 9.0, step=1.0, value=0.0, label="padding_value", show_value=True)
    mo.hstack([pk_lengths, pk_value], justify="start", gap=2)
    return pk_lengths, pk_value


@app.cell
def _(Unavailable, gui, mo, pk_lengths, pk_value, topic, viz):
    _p = gui.run(topic.padding_and_packing, lengths=pk_lengths.value, padding_value=pk_value.value)
    _out = (
        _p
        if isinstance(_p, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.nn.packed_sequence(
                        _p["padded"], _p["lengths"], _p["batch_sizes"], _p["sorted_indices"]
                    )
                ),
                gui.tensor(_p["data"], "PackedSequence.data"),
                gui.facts({_n: _v for _n, _v in _p.items() if _n not in ("padded", "data")}),
            ]
        )
    )
    gui.demo(
        topic.padding_and_packing,
        _out,
        note="Each value is 10·sequence + step. Colors are time steps; `#k` is where the element sits in `PackedSequence.data`, which goes column by column through the sequences sorted from longest to shortest.",
    )


@app.cell
def _(mo):
    wp_kind = mo.ui.dropdown(["RNN", "LSTM", "GRU"], value="GRU", label="layer")
    wp_seed = mo.ui.number(0, 99, value=0, label="seed")
    mo.hstack([wp_kind, wp_seed], justify="start", gap=2)
    return wp_kind, wp_seed


@app.cell
def _(gui, topic, wp_kind, wp_seed):
    gui.demo(
        topic.why_packing_matters,
        gui.facts(gui.run(topic.why_packing_matters, kind=wp_kind.value, seed=wp_seed.value)),
        note="Three sequences of lengths 6, 3 and 1 in one batch. The longest is right either way; the padded short ones are not.",
    )


@app.cell
def _(mo):
    em_pad = mo.ui.slider(0, 5, value=0, label="padding_idx", show_value=True)
    em_norm = mo.ui.slider(
        0.0, 3.0, step=0.5, value=0.0, label="max_norm (0 = off)", show_value=True
    )
    em_sparse = mo.ui.switch(value=False, label="sparse gradients")
    mo.hstack([em_pad, em_norm, em_sparse], justify="start", gap=2)
    return em_norm, em_pad, em_sparse


@app.cell
def _(Unavailable, em_norm, em_pad, em_sparse, gui, mo, topic, viz):
    _e = gui.run(
        topic.embedding_layer,
        padding_idx=em_pad.value,
        max_norm=em_norm.value,
        sparse=em_sparse.value,
    )
    _out = (
        _e
        if isinstance(_e, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.nn.matrix_grid(
                        {"embedding weight (row = token id)": _e["weight"]},
                        diverging=True,
                        cell=0.6,
                    )
                ),
                gui.tensor(_e["tokens"], "tokens"),
                gui.facts(_e["facts"]),
            ]
        )
    )
    gui.demo(
        topic.embedding_layer,
        _out,
        note="Move `padding_idx`: that row of the table is all zeros and gets no gradient.",
    )


@app.cell
def _(mo):
    bag_mode = mo.ui.dropdown(["mean", "sum", "max"], value="mean", label="mode")
    bag_mode
    return (bag_mode,)


@app.cell
def _(Unavailable, bag_mode, gui, mo, topic):
    _b = gui.run(topic.embedding_bag, mode=bag_mode.value)
    _out = (
        _b
        if isinstance(_b, Unavailable)
        else mo.vstack([gui.tensor(_b["output"], "one row per bag"), gui.facts(_b["facts"])])
    )
    gui.demo(
        topic.embedding_bag,
        _out,
        note="Choose `sum` to see `per_sample_weights`; the other modes reject it.",
    )


@app.cell
def _(gui, mo):
    tr_kind = mo.ui.dropdown(["RNN", "LSTM", "GRU"], value="GRU", label="layer")
    tr_hidden = mo.ui.slider(4, 64, step=4, value=32, label="hidden size", show_value=True)
    tr_steps = mo.ui.slider(50, 600, step=50, value=300, label="steps", show_value=True)
    tr_noise = mo.ui.slider(0.0, 0.5, step=0.05, value=0.1, label="noise", show_value=True)
    tr_log = mo.ui.switch(value=False, label="log to TensorBoard")
    # Training takes a few seconds, so it waits for the button.
    tr_button = gui.run_button("Train")
    mo.hstack([tr_kind, tr_hidden, tr_steps, tr_noise, tr_log, tr_button], justify="start", gap=2)
    return tr_button, tr_hidden, tr_kind, tr_log, tr_noise, tr_steps


@app.cell
def _(
    gui,
    mo,
    tb,
    topic,
    tr_button,
    tr_hidden,
    tr_kind,
    tr_log,
    tr_noise,
    tr_steps,
    training,
    viz,
):
    def _train():
        _writer = tb.make_writer(topic.TOPIC.id) if tr_log.value else None
        _result = {}
        _steps = topic.train_forecaster(
            kind=tr_kind.value,
            hidden_size=tr_hidden.value,
            steps=tr_steps.value,
            noise=tr_noise.value,
            writer=_writer,
            result=_result,
        )

        def _render(records):
            return gui.figure(
                viz.line_chart(
                    {"training loss (MSE)": training.history(records)["loss"]}, logy=True
                )
            )

        _records = gui.live(_steps, _render, every=20, title=f"Training the {tr_kind.value}")
        if _writer is not None:
            _writer.close()
        _curves = {_n: _result[_n].tolist() for _n in ("input", "target", "prediction")}
        return mo.vstack(
            [
                _render(_records),
                gui.figure(
                    viz.line_chart(
                        {
                            "noisy input": _curves["input"],
                            "target (next clean value)": _curves["target"],
                            "prediction": _curves["prediction"],
                        },
                        x=range(len(_curves["input"])),
                        xlabel="time step",
                        title="one held-out sequence",
                    )
                ),
                gui.facts({_n: _v for _n, _v in _result.items() if isinstance(_v, float)}),
            ]
        )

    _out = _train() if tr_button.value else mo.md("*Press **Train** to run this demo.*")
    gui.demo(
        topic.train_forecaster,
        _out,
        note="The model sees a noisy sine and predicts its next clean value. Compare its test error with the two baselines, and its error on the first steps (frequency still unknown) with the later ones. With logging on, run `uv run tensorboard --logdir runs` to compare runs.",
    )


if __name__ == "__main__":
    app.run()
