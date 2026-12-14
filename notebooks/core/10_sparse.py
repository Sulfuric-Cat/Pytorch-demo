import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="core/10 · Sparse tensors")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t10_sparse as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    layout_block = mo.ui.dropdown(["1", "2"], value="2", label="block size for BSR / BSC")
    layout_block
    return (layout_block,)


@app.cell
def _(Unavailable, gui, layout_block, mo, topic, viz):
    _r = gui.run(topic.layouts, block=int(layout_block.value))
    gui.demo(
        topic.layouts,
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.numerics.sparse_layouts(_r)),
                gui.table([{"storage": _k, **_v} for _k, _v in _r["facts"].items()]),
            ]
        ),
        note="Grey: index arrays. Blue: stored values. Read CSR as: row *r* owns the entries from `crow_indices[r]` up to `crow_indices[r + 1]`. For a matrix this small every sparse layout is larger than the dense one.",
    )


@app.cell
def _(Unavailable, gui, topic):
    _r = gui.run(topic.constructors)
    gui.demo(
        topic.constructors,
        _r
        if isinstance(_r, Unavailable)
        else gui.table(
            [
                {"call": _k, **(_v if isinstance(_v, dict) else {"layout": str(_v)})}
                for _k, _v in _r.items()
            ]
        ),
    )


@app.cell
def _(Unavailable, gui, layout_block, mo, topic, viz):
    _r = gui.run(topic.conversions, block=int(layout_block.value))
    gui.demo(
        topic.conversions,
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.category_matrix(
                        _r["matrix"],
                        [f"from {_n}" for _n in _r["names"]],
                        [f"to {_n}" for _n in _r["names"]],
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        ),
        note="Uses the block size chosen above.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.hybrid_and_uncoalesced, gui.facts(gui.run(topic.hybrid_and_uncoalesced)))


@app.cell
def _(mo):
    memory_n = mo.ui.dropdown(["64", "128", "512"], value="128", label="matrix size n")
    memory_block = mo.ui.dropdown(["2", "4", "8"], value="4", label="block size")
    mo.hstack([memory_n, memory_block], justify="start", gap=2)
    return memory_block, memory_n


@app.cell
def _(Unavailable, gui, memory_block, memory_n, mo, topic, viz):
    _r = gui.run(topic.memory_vs_density, n=int(memory_n.value), block=int(memory_block.value))
    gui.demo(
        topic.memory_vs_density,
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.numerics.loglog_chart(
                        _r["bytes"],
                        _r["density"],
                        xlabel="density (share of non-zero elements)",
                        ylabel="bytes",
                        xbase=10,
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        ),
        note="CSR and CSC coincide, as do BSR and BSC. Where a curve crosses the flat dense line, that layout stops saving memory.",
    )


@app.cell
def _(Unavailable, gui, mo, topic):
    _r = gui.run(topic.sparse_ops)
    gui.demo(
        topic.sparse_ops,
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.table(_r["rows"]),
                mo.md("**Solving a sparse linear system**"),
                gui.facts(_r["solve"]),
            ]
        ),
        note="Results are shown densified. The input is the 4×6 matrix from the first demo.",
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.zero_preserving_functions,
        gui.table(gui.run(topic.zero_preserving_functions), page_size=40),
        note="The unsupported rows at the end are exactly the functions with f(0) ≠ 0.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.invariants, gui.facts(gui.run(topic.invariants)))


@app.cell
def _(gui, mo):
    timing_n = mo.ui.slider(500, 4000, step=500, value=1500, label="matrix size n", show_value=True)
    timing_columns = mo.ui.slider(1, 128, value=32, label="columns of X", show_value=True)
    # Large matrices take a few seconds to build and convert.
    timing_button = gui.run_button("Measure")
    mo.hstack([timing_n, timing_columns, timing_button], justify="start", gap=2)
    return timing_button, timing_columns, timing_n


@app.cell
def _(
    Unavailable,
    gui,
    mo,
    timing_button,
    timing_columns,
    timing_n,
    topic,
    viz,
):
    if timing_button.value:
        _r = gui.run(topic.matmul_timing, n=timing_n.value, columns=timing_columns.value)
        _out = (
            _r
            if isinstance(_r, Unavailable)
            else gui.figure(
                viz.numerics.loglog_chart(
                    _r["milliseconds"],
                    _r["density"],
                    xlabel="density of A",
                    ylabel=f"milliseconds for A @ X on {_r['device']}",
                    xbase=10,
                )
            )
        )
    else:
        _out = mo.md("*Press the button to run this demo.*")
    gui.demo(
        topic.matmul_timing,
        _out,
        note="A measurement, not a law: it changes with the machine, the thread count and whatever else is running.",
    )


@app.cell
def _(mo):
    grad_vocab = mo.ui.slider(
        1000, 50000, step=1000, value=1000, label="vocabulary", show_value=True
    )
    grad_batch = mo.ui.slider(2, 64, value=8, label="tokens in the batch", show_value=True)
    mo.hstack([grad_vocab, grad_batch], justify="start", gap=2)
    return grad_batch, grad_vocab


@app.cell
def _(grad_batch, grad_vocab, gui, topic):
    gui.demo(
        topic.sparse_gradients,
        gui.facts(gui.run(topic.sparse_gradients, vocab=grad_vocab.value, batch=grad_batch.value)),
        note="The dense gradient grows with the vocabulary, the sparse one only with the batch.",
    )


@app.cell
def _(gui, topic):
    _r = gui.run(topic.semi_structured)
    gui.demo(
        topic.semi_structured,
        _r if not isinstance(_r, dict) else gui.facts(_r),
        note="Prototype feature; needs an NVIDIA GPU.",
    )


if __name__ == "__main__":
    app.run()
