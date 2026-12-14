import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/04 · Elementwise math, broadcasting and reductions",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t04_math_ops as topic

    return gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui, topic):
    gui.demo(topic.constants, gui.facts(gui.run(topic.constants)))


@app.cell
def _(mo):
    shapes = mo.ui.dropdown(
        {
            "(3, 1) and (4,)": ((3, 1), (4,)),
            "(3,) and (3, 1): the accidental outer product": ((3,), (3, 1)),
            "(2, 3) and (3,)": ((2, 3), (3,)),
            "(2, 3) and ()": ((2, 3), ()),
            "(2, 1, 3) and (4, 1)": ((2, 1, 3), (4, 1)),
            "(2, 3) and (3, 2): not broadcastable": ((2, 3), (3, 2)),
        },
        value="(3, 1) and (4,)",
        label="shapes of a and b",
    )
    shapes
    return (shapes,)


@app.cell
def _(gui, mo, shapes, topic, viz):
    _b = gui.run(topic.broadcasting, shape_a=shapes.value[0], shape_b=shapes.value[1])
    _parts = [gui.table(_b["steps"])]
    if _b["error"]:
        _parts.append(mo.callout(mo.md(f"`broadcast_shapes` raised: {_b['error']}"), kind="danger"))
    else:
        _parts.append(gui.figure(viz.tensors.broadcast_figure(_b["a"], _b["b"], _b["a + b"])))
        _parts.append(
            gui.facts({_k: _v for _k, _v in _b.items() if "broadcast" in _k or "shares" in _k})
        )
    gui.demo(
        topic.broadcasting,
        mo.vstack(_parts),
        note=(
            "Pale cells are stretched copies: they exist only as a stride of 0. A 3-D result is "
            "drawn with its leading dimensions stacked into rows."
        ),
    )


@app.cell
def _(mo, topic):
    family = mo.ui.dropdown(
        topic.pointwise_gallery()["choices"], value="trigonometric", label="family"
    )
    points = mo.ui.slider(11, 801, step=10, value=401, label="grid points", show_value=True)
    mo.hstack([family, points], justify="start", gap=2)
    return family, points


@app.cell
def _(family, gui, mo, points, topic, viz):
    _g = gui.run(topic.pointwise_gallery, family=family.value, points=points.value)
    gui.demo(
        topic.pointwise_gallery,
        mo.vstack(
            [
                gui.figure(viz.tensors.curve_grid(_g["x"], _g["curves"])),
                mo.accordion({"The functions in every family": gui.code(topic.unary_families)}),
            ]
        ),
        note=(
            "One panel per function. Gaps are where the function is undefined and returns nan. "
            "Axes are clipped near poles (tan, digamma) so the rest of the curve stays visible."
        ),
    )


@app.cell
def _(mo, topic):
    binary_family = mo.ui.dropdown(
        topic.binary_gallery()["choices"], value="arithmetic", label="family"
    )
    binary_family
    return (binary_family,)


@app.cell
def _(binary_family, gui, mo, topic, viz):
    _s = gui.run(topic.binary_gallery, family=binary_family.value)
    _lo, _hi = float(_s["axis"][0]), float(_s["axis"][-1])
    gui.demo(
        topic.binary_gallery,
        mo.vstack(
            [
                gui.figure(
                    viz.tensors.signed_heatmaps(
                        _s["surfaces"],
                        extent=(_lo, _hi, _lo, _hi),
                        xlabel="x",
                        ylabel="y",
                        robust=0.9,
                    )
                ),
                mo.accordion({"The functions in every family": gui.code(topic.binary_families)}),
            ]
        ),
        note=(
            "Each panel is f(x, y): red positive, blue negative, white zero, grey undefined "
            "(nan). Compare `fmod` and `remainder`, or the three rounding modes of `div`."
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.aliases, gui.table(gui.run(topic.aliases), page_size=25))


@app.cell
def _(gui, topic):
    gui.demo(
        topic.division_modes,
        gui.table(gui.run(topic.division_modes)),
        note="The rows with one negative operand are where the variants disagree.",
    )


@app.cell
def _(mo):
    bit_a = mo.ui.slider(0, 31, value=12, label="a", show_value=True)
    bit_b = mo.ui.slider(0, 31, value=10, label="b", show_value=True)
    bit_shift = mo.ui.slider(0, 2, value=2, label="shift", show_value=True)
    mo.hstack([bit_a, bit_b, bit_shift], justify="start", gap=2)
    return bit_a, bit_b, bit_shift


@app.cell
def _(bit_a, bit_b, bit_shift, gui, topic):
    gui.demo(
        topic.bitwise_and_logical,
        gui.table(
            gui.run(topic.bitwise_and_logical, a=bit_a.value, b=bit_b.value, shift=bit_shift.value)
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.float_tools, gui.facts(gui.run(topic.float_tools)))


@app.cell
def _(mo):
    weight = mo.ui.slider(0.0, 1.0, step=0.05, value=0.25, label="lerp weight", show_value=True)
    weight
    return (weight,)


@app.cell
def _(gui, topic, weight):
    gui.demo(
        topic.fused_arithmetic, gui.facts(gui.run(topic.fused_arithmetic, weight=weight.value))
    )


@app.cell
def _(mo):
    dim = mo.ui.dropdown(
        {"None (all elements)": None, "0 (collapse the rows)": 0, "1 (collapse the columns)": 1},
        value="0 (collapse the rows)",
        label="dim",
    )
    keepdim = mo.ui.switch(value=False, label="keepdim")
    mo.hstack([dim, keepdim], justify="start", gap=2)
    return dim, keepdim


@app.cell
def _(dim, gui, keepdim, mo, topic, viz):
    _r = gui.run(topic.reductions, dim=dim.value, keepdim=keepdim.value)
    gui.demo(
        topic.reductions,
        mo.vstack(
            [
                gui.figure(
                    viz.tensors.reduction_figure(
                        _r["x"], _r["sum over dim 0"], _r["sum over dim 1"], "sum"
                    )
                ),
                gui.table(_r["table"], page_size=25),
            ]
        ),
        note=(
            "The figure shows `sum` both ways: `dim=0` leaves one value per column, `dim=1` one "
            "per row. The table applies every reduction with the `dim` and `keepdim` chosen above."
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.reduction_details, gui.facts(gui.run(topic.reduction_details)))


@app.cell
def _(gui, topic):
    gui.demo(topic.nan_reductions, gui.table(gui.run(topic.nan_reductions)))


@app.cell
def _(mo):
    k = mo.ui.slider(1, 8, value=2, label="k", show_value=True)
    descending = mo.ui.switch(value=False, label="descending")
    mo.hstack([k, descending], justify="start", gap=2)
    return descending, k


@app.cell
def _(descending, gui, k, topic):
    gui.demo(
        topic.order_statistics,
        gui.facts(gui.run(topic.order_statistics, k=k.value, descending=descending.value)),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.comparisons, gui.facts(gui.run(topic.comparisons)))


@app.cell
def _(mo):
    bins = mo.ui.slider(2, 20, value=5, label="bins", show_value=True)
    bins
    return (bins,)


@app.cell
def _(bins, gui, mo, topic, viz):
    _c = gui.run(topic.counting, bins=bins.value)
    _edges = _c["histogram(...).bin_edges"].tolist()
    _bars = {
        f"{_lo:.1f} to {_hi:.1f}": _count
        for _lo, _hi, _count in zip(
            _edges[:-1], _edges[1:], _c["histogram(...).hist"].tolist(), strict=True
        )
    }
    gui.demo(
        topic.counting,
        mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(
                        _bars, ylabel="count", title="torch.histogram of 1000 normal samples"
                    )
                ),
                gui.facts(_c),
            ]
        ),
    )


@app.cell
def _(mo):
    steps = mo.ui.slider(10, 200, step=10, value=60, label="steps", show_value=True)
    seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([steps, seed], justify="start", gap=2)
    return seed, steps


@app.cell
def _(gui, seed, steps, topic, viz):
    _w = gui.run(topic.cumulative, steps=steps.value, seed=seed.value)
    gui.demo(
        topic.cumulative,
        gui.figure(
            viz.tensors.line_panels(
                [
                    {
                        "title": "a random walk and its running extremes",
                        "series": {
                            "cumsum(step)": _w["cumsum(step)"],
                            "cummax": _w["cummax(walk).values"],
                            "cummin": _w["cummin(walk).values"],
                        },
                        "xlabel": "index",
                    },
                    {
                        "title": "diff undoes cumsum",
                        "series": {
                            "step": _w["step"],
                            "diff(walk, prepend=0)": _w["diff(walk, prepend=0)"],
                        },
                        "xlabel": "index",
                    },
                    {
                        "title": "compounding and log-space sums",
                        "series": {
                            "cumprod(1 + 0.02 * step)": _w["cumprod(1 + 0.02 * step)"],
                            "logcumsumexp(step)": _w["logcumsumexp(step)"],
                        },
                        "xlabel": "index",
                    },
                    {
                        "title": "derivative estimates of the walk",
                        "series": {
                            "gradient(walk)": _w["gradient(walk)"],
                            "diff(walk, n=2)": _w["diff(walk, n=2)"],
                        },
                        "xlabel": "index",
                    },
                ]
            )
        ),
        note="In the second panel the two curves coincide: `diff` recovers the steps exactly.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.einsum_table, gui.table(gui.run(topic.einsum_table)))


@app.cell
def _(mo):
    grid_n = mo.ui.slider(2, 5, value=3, label="n", show_value=True)
    grid_n
    return (grid_n,)


@app.cell
def _(grid_n, gui, topic, viz):
    gui.demo(
        topic.grids_and_combinations,
        gui.figure(
            viz.tensors.cell_panels(
                {
                    _k: _v
                    for _k, _v in gui.run(topic.grids_and_combinations, n=grid_n.value).items()
                    if hasattr(_v, "shape")
                },
                columns=4,
            )
        ),
        note="`xs = arange(n)` and `ys = [0, 10]`. Compare the two `meshgrid` conventions.",
    )


@app.cell
def _(mo):
    offset = mo.ui.slider(-2, 2, value=0, label="diagonal offset", show_value=True)
    offset
    return (offset,)


@app.cell
def _(gui, offset, topic, viz):
    gui.demo(
        topic.triangles_and_diagonals,
        gui.figure(
            viz.tensors.cell_panels(
                gui.run(topic.triangles_and_diagonals, offset=offset.value), columns=3
            )
        ),
    )


@app.cell
def _(gui, mo, topic, viz):
    _d = gui.run(topic.statistics_and_distances)
    gui.demo(
        topic.statistics_and_distances,
        mo.vstack(
            [
                gui.figure(
                    viz.tensors.signed_heatmaps(
                        {"corrcoef of x, 2x + noise/2, noise": _d["corrcoef(variables)"]},
                        annotate=True,
                    )
                ),
                gui.facts({_k: _v for _k, _v in _d.items() if _k != "corrcoef(variables)"}),
            ]
        ),
    )


if __name__ == "__main__":
    app.run()
