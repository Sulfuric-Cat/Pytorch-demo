import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="core/11 · Masked and nested tensors")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t11_masked_nested as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    mo.md("""
    ## torch.masked
    """)


@app.cell
def _(mo):
    basics_keep = mo.ui.slider(
        0.1, 1.0, step=0.1, value=0.6, label="share of elements specified", show_value=True
    )
    basics_seed = mo.ui.number(0, 99, value=0, label="seed")
    mo.hstack([basics_keep, basics_seed], justify="start", gap=2)
    return basics_keep, basics_seed


@app.cell
def _(Unavailable, basics_keep, basics_seed, gui, mo, topic, viz):
    _r = gui.run(topic.masked_basics, keep=basics_keep.value, seed=basics_seed.value)
    gui.demo(
        topic.masked_basics,
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.tensors.cell_panels(
                        {"data (grey = mask is False)": _r["data"]},
                        highlight={"data (grey = mask is False)": _r["mask"]},
                    )
                ),
                gui.facts({_k: _v for _k, _v in _r.items() if _k not in ("data", "mask")}),
            ]
        ),
        note="Lower the slider until a column has no specified element: its `amax` becomes `--`.",
    )


@app.cell
def _(mo):
    trick_empty = mo.ui.switch(value=True, label="a row with nothing specified")
    trick_garbage = mo.ui.switch(value=True, label="NaN / inf stored under the mask")
    trick_nan = mo.ui.switch(value=False, label="a genuine NaN among the specified values")
    mo.hstack([trick_empty, trick_garbage, trick_nan], justify="start", gap=2)
    return trick_empty, trick_garbage, trick_nan


@app.cell
def _(Unavailable, gui, mo, topic, trick_empty, trick_garbage, trick_nan, viz):
    _r = gui.run(
        topic.masked_vs_nan_tricks,
        empty_row=trick_empty.value,
        garbage_under_mask=trick_garbage.value,
        real_nan=trick_nan.value,
    )
    gui.demo(
        topic.masked_vs_nan_tricks,
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.tensors.cell_panels(
                        {"data (grey = mask is False)": _r["data"]},
                        highlight={"data (grey = mask is False)": _r["mask"]},
                    )
                ),
                gui.table(_r["table"]),
                gui.facts({_k: _v for _k, _v in _r.items() if _k not in ("data", "mask", "table")}),
            ]
        ),
        note=(
            "Only MaskedTensor says `--` for the empty row; the others return 0, nan or -inf, "
            "which look like results. Multiplying by the mask lets hidden NaN/inf leak. A "
            "genuine NaN is kept by MaskedTensor and torch.masked but silently dropped by "
            "nansum / nanmean."
        ),
    )


@app.cell
def _(mo):
    functions_dim = mo.ui.dropdown({"1 (rows)": 1, "0 (columns)": 0}, value="1 (rows)", label="dim")
    functions_dim
    return (functions_dim,)


@app.cell
def _(functions_dim, gui, topic):
    gui.demo(
        topic.masked_functions,
        gui.table(gui.run(topic.masked_functions, dim=functions_dim.value), page_size=20),
        note=(
            "The input is the 3 x 4 tensor in the code; slice 1 has no specified element. "
            "With dim 0 the tensor is transposed first, so the same slice is reduced."
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.masked_operations, gui.facts(gui.run(topic.masked_operations)))


@app.cell
def _(mo):
    grad_threshold = mo.ui.slider(
        -20.0, 100.0, step=5.0, value=0.0, label="use exp(x) where x <", show_value=True
    )
    grad_threshold
    return (grad_threshold,)


@app.cell
def _(grad_threshold, gui, topic):
    gui.demo(
        topic.masked_gradients,
        gui.facts(gui.run(topic.masked_gradients, threshold=grad_threshold.value)),
        note=(
            "exp(x) overflows float32 above x ≈ 88.7. Raise the threshold above 100 and both "
            "overflowing elements are in the chosen branch: their gradient is an honest inf, "
            "and no nan is left."
        ),
    )


@app.cell
def _(mo):
    mo.md("""
    ## torch.nested
    """)


@app.cell
def _(mo):
    build_lengths = [
        mo.ui.slider(1, 8, value=_n, label=f"length {_i}", show_value=True)
        for _i, _n in enumerate((3, 5, 2))
    ]
    build_features = mo.ui.slider(1, 6, value=4, label="features", show_value=True)
    mo.hstack([*build_lengths, build_features], justify="start", gap=2)
    return build_features, build_lengths


@app.cell
def _(Unavailable, build_features, build_lengths, gui, mo, topic, viz):
    _lengths = tuple(_s.value for _s in build_lengths)
    _r = gui.run(topic.nested_construction, lengths=_lengths, features=build_features.value)
    gui.demo(
        topic.nested_construction,
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.numerics.ragged_batch(_r["lengths"])),
                gui.facts(_r),
            ]
        ),
        note="Each cell is one row of `features` numbers. Colors alternate per sequence.",
    )


@app.cell
def _(mo):
    pad_value = mo.ui.number(-10.0, 10.0, step=0.5, value=-1.0, label="padding value")
    pad_value
    return (pad_value,)


@app.cell
def _(gui, pad_value, topic):
    gui.demo(
        topic.padded_conversions,
        gui.facts(gui.run(topic.padded_conversions, padding=pad_value.value)),
        note=(
            "The jagged rows above show two departures from the docs in this build: "
            "`output_size` only affects the ragged dim, and a too-small size truncates "
            "instead of raising."
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.nested_operations, gui.facts(gui.run(topic.nested_operations)))


@app.cell
def _(mo):
    cost_batch = mo.ui.slider(4, 64, step=4, value=32, label="batch size", show_value=True)
    cost_mean = mo.ui.slider(5, 120, step=5, value=40, label="mean length", show_value=True)
    cost_max = mo.ui.slider(32, 512, step=32, value=256, label="max length", show_value=True)
    mo.hstack([cost_batch, cost_mean, cost_max], justify="start", gap=2)
    return cost_batch, cost_max, cost_mean


@app.cell
def _(Unavailable, cost_batch, cost_max, cost_mean, gui, mo, topic, viz):
    _r = gui.run(
        topic.padding_cost,
        batch=cost_batch.value,
        mean_length=cost_mean.value,
        max_length=cost_max.value,
    )
    gui.demo(
        topic.padding_cost,
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.numerics.ragged_batch(_r["lengths"])),
                gui.figure(
                    viz.bar_chart(
                        {_k: _p / _n for _k, (_n, _p) in _r["costs"].items()},
                        ylabel="padded cost / nested cost",
                        horizontal=True,
                    )
                ),
                gui.facts({_k: _v for _k, _v in _r.items() if _k not in ("lengths", "costs")}),
            ]
        ),
        note=(
            "The top picture is the padded batch, the bottom one the same tokens packed. "
            "Attention suffers most because its cost grows with length squared. The CPU "
            "timing often shows no gain: jagged nested tensors are a Python tensor subclass, "
            "and the docs recommend using them with torch.compile."
        ),
    )


@app.cell
def _(mo):
    attn_heads = mo.ui.dropdown({"1": 1, "2": 2, "4": 4}, value="2", label="heads")
    attn_heads
    return (attn_heads,)


@app.cell
def _(attn_heads, gui, topic):
    gui.demo(
        topic.nested_attention,
        gui.facts(gui.run(topic.nested_attention, heads=attn_heads.value)),
        note="With 1 head, MultiheadAttention's fast path refuses: it needs an even head count.",
    )


if __name__ == "__main__":
    app.run()
