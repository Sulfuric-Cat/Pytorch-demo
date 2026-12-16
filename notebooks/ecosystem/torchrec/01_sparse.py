import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchrec/01 · Sparse data structures",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchrec import t01_sparse as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    jt_lengths = mo.ui.text(value="2, 0, 3, 1", label="lengths (one per sample)")
    jt_pad = mo.ui.slider(1, 8, value=4, label="to_padded_dense(desired_length=)", show_value=True)
    mo.hstack([jt_lengths, jt_pad], justify="start", gap=2)
    return jt_lengths, jt_pad


@app.cell
def _(Unavailable, gui, jt_lengths, jt_pad, mo, topic, viz):
    try:
        _r = gui.run(topic.jagged_tensor, lengths=jt_lengths.value, pad_to=jt_pad.value)
    except (ValueError, RuntimeError):
        # Not a list of non-negative whole numbers.
        _r = None
    if _r is None:
        _out = mo.md("*Type whole numbers separated by commas, for example `2, 0, 3, 1`.*")
    elif isinstance(_r, Unavailable):
        _out = _r
    else:
        _out = mo.vstack(
            [
                gui.figure(viz.eco_rec.jagged_layout(_r["values"], _r["lengths"], ["feature"])),
                gui.tensor(_r["padded"], "to_padded_dense (padding -1)"),
                gui.facts(_r["facts"]),
            ]
        )
    gui.demo(
        topic.jagged_tensor,
        _out,
        note="Each thin line under the buffer is an offset: sample i owns `values[offsets[i]:offsets[i+1]]`. An empty bag (length 0) is two equal offsets and costs no storage. Lower `desired_length` below the longest bag and `to_padded_dense` silently truncates.",
    )


@app.cell
def _(mo):
    kj_keys = mo.ui.multiselect(
        ["user", "item", "history", "page", "query"],
        value=["user", "item", "history"],
        label="keys",
    )
    kj_batch = mo.ui.slider(1, 6, value=3, label="batch size", show_value=True)
    kj_max = mo.ui.slider(0, 5, value=3, label="max ids per bag", show_value=True)
    kj_seed = mo.ui.number(0, 99, value=0, label="seed")
    mo.hstack([kj_keys, kj_batch, kj_max, kj_seed], justify="start", gap=2)
    return kj_batch, kj_keys, kj_max, kj_seed


@app.cell
def _(Unavailable, gui, kj_batch, kj_keys, kj_max, kj_seed, mo, topic, viz):
    _r = gui.run(
        topic.keyed_jagged_tensor,
        keys=kj_keys.value or ["user"],
        batch_size=kj_batch.value,
        max_ids=kj_max.value,
        seed=kj_seed.value,
    )
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.eco_rec.jagged_layout(_r["values"], _r["lengths"], _r["keys"])),
                gui.facts(
                    {
                        "lengths (key-major)": _r["lengths"],
                        "offsets": _r["offsets"],
                        **_r["facts"],
                    }
                ),
                mo.accordion(
                    {
                        "kjt[key] for every key": gui.facts(_r["per_key"]),
                        "one dict per sample": gui.table(
                            [{"sample": _i, **_s} for _i, _s in enumerate(_r["per_sample"])]
                        ),
                    }
                ),
            ]
        )
    )
    gui.demo(
        topic.keyed_jagged_tensor,
        _out,
        note="Thick lines separate keys, thin lines separate samples. `lengths` lists all samples of the first key, then all of the second: a key is one contiguous slice of the buffer, which is what lets an embedding module look up a whole feature with one kernel and lets a sharded model ship a feature to another rank in one piece.",
    )


@app.cell
def _(mo):
    op_order = mo.ui.dropdown(
        ["item,user", "user,item", "item,item,user"], value="item,user", label="permute to"
    )
    op_order
    return (op_order,)


@app.cell
def _(Unavailable, gui, mo, op_order, topic):
    _r = gui.run(topic.kjt_operations, order=op_order.value)
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.facts(
                    {
                        "permute(...)": _r["permuted"],
                        "split([1, 1])": _r["split"],
                        "concat([kjt, page])": _r["concat"],
                    }
                ),
                gui.facts(_r["facts"]),
            ]
        )
    )
    gui.demo(
        topic.kjt_operations,
        _out,
        note="The input KJT has keys user (values 10-12) and item (20-23). Permuting may repeat a key, which is how one feature can feed two tables. VBE (variable batch per key) sends 2 distinct users for a batch of 3 samples; `inverse_indices` tells the embedding module how to expand them back.",
    )


@app.cell
def _(mo):
    kt_batch = mo.ui.slider(1, 4, value=2, label="batch size", show_value=True)
    kt_dims = mo.ui.dropdown(
        {"2, 3, 1": (2, 3, 1), "4, 4": (4, 4), "1, 2, 3, 2": (1, 2, 3, 2)},
        value="2, 3, 1",
        label="dims per key",
    )
    mo.hstack([kt_batch, kt_dims], justify="start", gap=2)
    return kt_batch, kt_dims


@app.cell
def _(Unavailable, gui, kt_batch, kt_dims, mo, topic, viz):
    _r = gui.run(topic.keyed_tensor, batch_size=kt_batch.value, dims=kt_dims.value)
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_rec.keyed_tensor_layout(_r["values"], _r["keys"], _r["length_per_key"])
                ),
                mo.md(f"regroup into `{_r['groups']}` (g0 is a second KeyedTensor of -1s):"),
                mo.hstack([gui.tensor(_t, f"group {_i}") for _i, _t in enumerate(_r["grouped"])]),
                gui.facts(_r["facts"]),
            ]
        )
    )
    gui.demo(
        topic.keyed_tensor,
        _out,
        note="Value 10·k + j marks column j of key k. `regroup` gathers keys from several KeyedTensors into new dense blocks in one pass, the way a two-tower model splits pooled features into its user tower and item tower.",
    )


@app.cell
def _(mo):
    pc_batch = mo.ui.slider(64, 4096, step=64, value=512, label="samples", show_value=True)
    pc_alpha = mo.ui.slider(
        0.5, 3.0, step=0.1, value=1.5, label="power-law exponent", show_value=True
    )
    pc_max = mo.ui.slider(10, 1000, step=10, value=200, label="max length", show_value=True)
    mo.hstack([pc_batch, pc_alpha, pc_max], justify="start", gap=2)
    return pc_alpha, pc_batch, pc_max


@app.cell
def _(Unavailable, gui, mo, pc_alpha, pc_batch, pc_max, topic, viz):
    _r = gui.run(
        topic.padding_cost, batch_size=pc_batch.value, alpha=pc_alpha.value, max_length=pc_max.value
    )
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_rec.padding_cost(
                        _r["lengths"],
                        _r["facts"]["padded bytes"],
                        _r["facts"]["jagged bytes (values + lengths)"],
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        )
    )
    gui.demo(
        topic.padding_cost,
        _out,
        note="Lower the exponent for a heavier tail: one long history makes the padded batch as wide as that history for every sample. `size_in_bytes()` also counts the cached offsets, so it is a little above values + lengths.",
    )


if __name__ == "__main__":
    app.run()
