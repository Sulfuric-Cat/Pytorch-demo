import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="tensordict/03 · Stacking, lazy stacks and variable-size data",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.tensordict import t03_stacking as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    dense_dim = mo.ui.slider(0, 1, value=0, label="stack dim", show_value=True)
    dense_dim
    return (dense_dim,)


@app.cell
def _(dense_dim, gui, topic):
    gui.demo(topic.dense, gui.facts(gui.run(topic.dense, dim=dense_dim.value)))


@app.cell
def _(mo):
    lazy_n = mo.ui.slider(1, 10, value=4, label="samples", show_value=True)
    lazy_len = mo.ui.slider(1, 16, value=8, label="max length", show_value=True)
    lazy_read = mo.ui.dropdown(
        ["as_list", "as_padded_tensor", "as_nested_tensor"],
        value="as_padded_tensor",
        label="read the ragged entry",
    )
    lazy_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([lazy_n, lazy_len, lazy_read, lazy_seed], justify="start", gap=2)
    return lazy_len, lazy_n, lazy_read, lazy_seed


@app.cell
def _(
    Unavailable,
    gui,
    lazy_len,
    lazy_n,
    lazy_read,
    lazy_seed,
    mo,
    topic,
    viz,
):
    _l = gui.run(
        topic.lazy,
        n=lazy_n.value,
        max_len=lazy_len.value,
        read_as=lazy_read.value,
        seed=lazy_seed.value,
    )
    gui.demo(
        topic.lazy,
        _l
        if isinstance(_l, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_tensordict.ragged_picture(
                        _l["lengths"], title="tokens per sample (gray: what padding adds)"
                    )
                ),
                gui.facts({k: v for k, v in _l.items() if k != "lengths"}),
            ]
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.heterogeneous, gui.facts(gui.run(topic.heterogeneous)))


@app.cell
def _(mo):
    pad_n = mo.ui.slider(1, 12, value=6, label="samples", show_value=True)
    pad_len = mo.ui.slider(1, 16, value=10, label="max length", show_value=True)
    pad_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([pad_n, pad_len, pad_seed], justify="start", gap=2)
    return pad_len, pad_n, pad_seed


@app.cell
def _(Unavailable, gui, mo, pad_len, pad_n, pad_seed, topic, viz):
    _p = gui.run(topic.padding, n=pad_n.value, max_len=pad_len.value, seed=pad_seed.value)
    gui.demo(
        topic.padding,
        _p
        if isinstance(_p, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.heatmap_grid(
                        {
                            "tokens (0 = padding)": _p["tokens (padded)"],
                            "masks/tokens": _p["masks/tokens"].int(),
                        },
                        columns=2,
                    )
                ),
                gui.facts(
                    {k: v for k, v in _p.items() if k not in ("tokens (padded)", "masks/tokens")}
                ),
            ]
        ),
    )


@app.cell
def _(mo):
    mem_n = mo.ui.slider(4, 512, step=4, value=64, label="samples", show_value=True)
    mem_len = mo.ui.slider(2, 1000, value=200, label="max length", show_value=True)
    mem_feat = mo.ui.slider(1, 64, value=16, label="features", show_value=True)
    mem_spread = mo.ui.dropdown(
        ["uniform", "long tail", "nearly equal"], value="uniform", label="lengths"
    )
    mo.hstack([mem_n, mem_len, mem_feat, mem_spread], justify="start", gap=2)
    return mem_feat, mem_len, mem_n, mem_spread


@app.cell
def _(Unavailable, gui, mem_feat, mem_len, mem_n, mem_spread, mo, topic, viz):
    _m = gui.run(
        topic.memory,
        n=mem_n.value,
        max_len=mem_len.value,
        features=mem_feat.value,
        spread=mem_spread.value,
    )
    gui.demo(
        topic.memory,
        _m
        if isinstance(_m, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.eco_tensordict.memory_bars(_m["bytes"], title="tokens + emb")),
                gui.figure(
                    viz.eco_tensordict.ragged_picture(
                        _m["lengths"][:24],
                        pad_to=max(_m["lengths"]),
                        title="the first 24 samples, padded to the longest of all",
                    )
                ),
                gui.facts({k: v for k, v in _m.items() if k not in ("bytes", "lengths")}),
            ]
        ),
        note="Try 'long tail': a few long samples make every short one pay for their length.",
    )


@app.cell
def _(mo):
    pack_rows = mo.ui.slider(1, 10, value=5, label="rows", show_value=True)
    pack_rows
    return (pack_rows,)


@app.cell
def _(gui, pack_rows, topic):
    gui.demo(topic.packing, gui.facts(gui.run(topic.packing, rows=pack_rows.value)))


if __name__ == "__main__":
    app.run()
