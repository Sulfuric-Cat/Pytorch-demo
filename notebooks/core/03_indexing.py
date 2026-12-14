import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/03 · Indexing, joining and mutating",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t03_indexing as topic

    return gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    kind = mo.ui.dropdown(
        ["all", "basic", "integer array", "boolean mask"], value="all", label="show kind"
    )
    kind
    return (kind,)


@app.cell
def _(gui, kind, topic):
    _rows = [
        _row
        for _row in gui.run(topic.indexing_forms)
        if kind.value == "all" or _row["kind"].startswith(kind.value)
    ]
    gui.demo(
        topic.indexing_forms,
        gui.table(_rows, page_size=30),
        note=(
            "`x` is 3 × 4 and holds `row * 10 + column`, so each result names the cells it "
            "came from. Basic indexing gives views; integer arrays and masks give copies."
        ),
    )


@app.cell
def _(gui, mo, topic, viz):
    _a = gui.run(topic.index_assignment)
    gui.demo(
        topic.index_assignment,
        mo.vstack(
            [
                gui.figure(
                    viz.tensors.cell_panels(
                        {_k: _v for _k, _v in _a.items() if hasattr(_v, "shape")}, columns=2
                    )
                ),
                gui.facts({_k: _v for _k, _v in _a.items() if not hasattr(_v, "shape")}),
            ]
        ),
    )


@app.cell
def _(mo, topic):
    read_op = mo.ui.dropdown(
        topic.pick_by_index()["choices"], value="gather(x, 1, index)", label="function"
    )
    read_op
    return (read_op,)


@app.cell
def _(gui, mo, read_op, topic, viz):
    _r = gui.run(topic.pick_by_index, op=read_op.value)
    gui.demo(
        topic.pick_by_index,
        mo.vstack(
            [
                mo.md(f"```python\n{_r['code']}```"),
                gui.figure(
                    viz.tensors.cell_panels(
                        _r["panels"],
                        highlight={"x": _r["used"]},
                        plain=("index", "mask", "keys"),
                    )
                ),
                gui.facts(
                    {
                        "result shape": _r["result shape"],
                        "result shares storage with x": _r["result shares storage with x"],
                    }
                ),
            ]
        ),
        note=(
            "Colored cells of `x` are the ones that were read; a value keeps its color in the "
            "result. Index and mask panels are drawn in a neutral tint. The call that made the "
            "figure is shown above it."
        ),
    )


@app.cell
def _(gui, mo, topic):
    _f = gui.run(topic.find_positions)
    gui.demo(
        topic.find_positions,
        mo.vstack(
            [
                gui.tensor(_f["mask"], "mask"),
                gui.facts({_k: _v for _k, _v in _f.items() if _k != "mask"}),
            ]
        ),
    )


@app.cell
def _(mo, topic):
    write_op = mo.ui.dropdown(
        topic.write_by_index()["choices"], value="scatter(base, 0, index, src)", label="function"
    )
    write_op
    return (write_op,)


@app.cell
def _(gui, mo, topic, viz, write_op):
    _w = gui.run(topic.write_by_index, op=write_op.value)
    gui.demo(
        topic.write_by_index,
        mo.vstack(
            [
                mo.md(f"```python\n{_w['code']}```"),
                gui.figure(
                    viz.tensors.cell_panels(
                        _w["panels"],
                        # Grey marks "still the base value", in the base and in the result.
                        highlight={"result": _w["written"], "base": _w["written"] & False},
                        plain=("index", "mask"),
                    )
                ),
                gui.facts({"base unchanged": _w["base unchanged"]}),
            ]
        ),
        note=(
            "Colored cells of the result were written; grey ones still hold the base. Try "
            "`scatter_add`, where several source cells land on one target."
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.segment_sums, gui.facts(gui.run(topic.segment_sums)))


@app.cell
def _(mo):
    joiner = mo.ui.dropdown(
        [
            "cat(dim=0)",
            "cat(dim=-1)",
            "stack(dim=0)",
            "stack(dim=-1)",
            "vstack",
            "hstack",
            "dstack",
            "column_stack",
        ],
        value="cat(dim=0)",
        label="function",
    )
    joiner
    return (joiner,)


@app.cell
def _(gui, joiner, mo, topic, viz):
    _j = gui.run(topic.joining)
    _joined = _j["results"][joiner.value]
    gui.demo(
        topic.joining,
        mo.vstack(
            [
                gui.figure(
                    viz.tensors.cell_panels(
                        {
                            "a": _j["a"],
                            "b": _j["b"],
                            f"{joiner.value}  shape {tuple(_joined.shape)}": _joined,
                        }
                    )
                ),
                gui.table(_j["table"]),
                gui.facts(_j["aliases"]),
            ]
        ),
        note="A 3-D result is drawn with its leading dimensions stacked into rows.",
    )


@app.cell
def _(mo):
    length = mo.ui.slider(4, 10, value=6, label="length", show_value=True)
    parts = mo.ui.slider(2, 5, value=4, label="parts", show_value=True)
    mo.hstack([length, parts], justify="start", gap=2)
    return length, parts


@app.cell
def _(gui, length, mo, parts, topic, viz):
    _s = gui.run(topic.splitting, length=length.value, parts=parts.value)
    _show = [_name for _name in _s["pieces"] if "(x, " in _name][:4]
    gui.demo(
        topic.splitting,
        mo.vstack(
            [
                *[
                    gui.figure(viz.tensors.pieces_figure(_s["pieces"][_name], title=_name))
                    for _name in _show
                ],
                gui.table(_s["table"]),
            ]
        ),
        note=(
            "With 6 elements and 4 parts: `split` makes pieces of size 4, `chunk` returns only "
            "3 pieces, `tensor_split` returns exactly 4."
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.reshape_family, gui.table(gui.run(topic.reshape_family), page_size=30))


@app.cell
def _(mo):
    shift = mo.ui.slider(-3, 3, value=1, label="roll shift", show_value=True)
    turns = mo.ui.slider(0, 3, value=1, label="rot90 turns", show_value=True)
    mo.hstack([shift, turns], justify="start", gap=2)
    return shift, turns


@app.cell
def _(gui, shift, topic, turns, viz):
    gui.demo(
        topic.rearranging,
        gui.figure(
            viz.tensors.cell_panels(
                gui.run(topic.rearranging, shift=shift.value, turns=turns.value), columns=3
            )
        ),
        note="Values are `row * 10 + column` of the source, so each cell shows where it came from.",
    )


@app.cell
def _(gui, mo, topic):
    _i = gui.run(topic.inplace_and_out)
    gui.demo(
        topic.inplace_and_out,
        mo.vstack(
            [
                gui.facts({_k: _v for _k, _v in _i.items() if _k != "errors"}),
                mo.md("**What in-place operations refuse**"),
                gui.facts(_i["errors"]),
            ]
        ),
    )


if __name__ == "__main__":
    app.run()
