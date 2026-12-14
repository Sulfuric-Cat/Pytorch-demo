import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="core/05 · Linear algebra")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t05_linalg as topic

    return gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    n = mo.ui.slider(2, 8, value=4, label="n", show_value=True)
    seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([n, seed], justify="start", gap=2)
    return n, seed


@app.cell
def _(gui, n, seed, topic):
    gui.demo(
        topic.matrix_properties,
        gui.facts(gui.run(topic.matrix_properties, n=n.value, seed=seed.value)),
        note="`n` and `seed` here also drive the inverses and experimental demos further down.",
    )


@app.cell
def _(gui, mo, topic, viz):
    _n = gui.run(topic.norms)
    gui.demo(
        topic.norms,
        mo.vstack(
            [
                gui.figure(
                    viz.tensors.xy_curves(
                        _n["unit balls"], title="all vectors with vector_norm(v, ord=p) = 1"
                    )
                ),
                mo.md("**vector_norm of [3, -4, 0]**"),
                gui.facts(_n["vector_norm"]),
                mo.md("**matrix_norm of [[1, 2], [3, 4]]**"),
                gui.facts(_n["matrix_norm"]),
                mo.md("**linalg.norm picks one of the two**"),
                gui.facts(_n["norm"]),
            ]
        ),
    )


@app.cell
def _(mo, topic):
    kind = mo.ui.dropdown(list(topic.DECOMPOSITIONS), value="qr", label="decomposition")
    size = mo.ui.slider(2, 8, value=5, label="n", show_value=True)
    dseed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([kind, size, dseed], justify="start", gap=2)
    return dseed, kind, size


@app.cell
def _(dseed, gui, kind, mo, size, topic, viz):
    _d = gui.run(topic.decompositions, kind=kind.value, n=size.value, seed=dseed.value)
    gui.demo(
        topic.decompositions,
        mo.vstack(
            [
                gui.figure(
                    viz.tensors.factor_heatmaps(
                        {"A": _d["A"], **_d["factors"]},
                        title=f"{_d['identity']}     reconstruction error "
                        f"{_d['reconstruction error']:.1e}",
                    )
                ),
                gui.facts(_d["checks"]),
                mo.accordion({"How each decomposition is computed": gui.code(topic.decompose)}),
            ]
        ),
        note=(
            "Red is positive, blue negative, white zero; each factor has its own scale. Look "
            "for the structure: triangles of zeros, a diagonal, a permutation."
        ),
    )


@app.cell
def _(mo):
    spectrum_n = mo.ui.slider(10, 80, step=10, value=80, label="matrix size", show_value=True)
    spectrum_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([spectrum_n, spectrum_seed], justify="start", gap=2)
    return spectrum_n, spectrum_seed


@app.cell
def _(gui, mo, spectrum_n, spectrum_seed, topic, viz):
    _s = gui.run(topic.spectra, n=spectrum_n.value, seed=spectrum_seed.value)
    gui.demo(
        topic.spectra,
        mo.vstack(
            [
                gui.figure(
                    viz.tensors.xy_curves(
                        {
                            "eigvals(A)": (
                                _s["eigvals(A) real part"],
                                _s["eigvals(A) imaginary part"],
                            ),
                            "eigvalsh(symmetric)": (
                                _s["eigvalsh(symmetric)"],
                                _s["eigvalsh(symmetric)"] * 0,
                            ),
                        },
                        title="eigenvalues in the complex plane",
                        xlabel="real part",
                        ylabel="imaginary part",
                        dots=True,
                    )
                ),
                gui.facts({_k: _v for _k, _v in _s.items() if not hasattr(_v, "shape")}),
            ]
        ),
        note=(
            "The general matrix scatters its eigenvalues over a disk, in mirror-image pairs; "
            "the symmetric one keeps them on the real axis."
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.solvers, gui.table(gui.run(topic.solvers)))


@app.cell
def _(mo):
    degree = mo.ui.slider(0, 12, value=3, label="degree", show_value=True)
    samples = mo.ui.slider(5, 100, step=5, value=30, label="points", show_value=True)
    noise = mo.ui.slider(0.0, 1.0, step=0.05, value=0.2, label="noise", show_value=True)
    mo.hstack([degree, samples, noise], justify="start", gap=2)
    return degree, noise, samples


@app.cell
def _(degree, gui, mo, noise, samples, topic, viz):
    _l = gui.run(topic.least_squares, points=samples.value, degree=degree.value, noise=noise.value)
    gui.demo(
        topic.least_squares,
        mo.vstack(
            [
                gui.figure(
                    viz.tensors.line_panels(
                        [
                            {
                                "x": _l["dense x"],
                                "series": {
                                    f"degree {degree.value} fit": _l["fit"],
                                    "sin(3x), the truth": _l["truth"],
                                },
                                "scatter": {"noisy samples": (_l["x"], _l["y"])},
                                "xlabel": "x",
                                "ylim": (-2.0, 2.0),
                            }
                        ],
                        columns=1,
                        height=3.2,
                    )
                ),
                gui.facts({_k: _v for _k, _v in _l.items() if not hasattr(_v, "shape")}),
            ]
        ),
        note=(
            "Raise the degree: the fit follows the noise, and the condition number of the "
            "design matrix (and its square, for the normal equations) climbs."
        ),
    )


@app.cell
def _(gui, mo, topic, viz):
    _c = gui.run(topic.conditioning)
    _cond = _c["condition number"]
    gui.demo(
        topic.conditioning,
        mo.vstack(
            [
                gui.figure(
                    viz.tensors.line_panels(
                        [
                            {
                                "x": _cond,
                                "series": {
                                    "float32 error": _c["relative error float32"],
                                    "float64 error": _c["relative error float64"],
                                    "cond × eps(float32)": [_k * _c["eps float32"] for _k in _cond],
                                    "cond × eps(float64)": [_k * _c["eps float64"] for _k in _cond],
                                },
                                "logx": True,
                                "logy": True,
                                "markers": True,
                                "xlabel": "condition number of A",
                                "ylabel": "relative error of solve(A, b)",
                            }
                        ],
                        columns=1,
                        height=3.4,
                    )
                ),
                gui.table(
                    [
                        {
                            "cond(A)": _k,
                            "float32 error": _e32,
                            "float64 error": _e64,
                        }
                        for _k, _e32, _e64 in zip(
                            _c["cond(A) measured"],
                            _c["relative error float32"],
                            _c["relative error float64"],
                            strict=True,
                        )
                    ]
                ),
            ]
        ),
        note=(
            "Both axes are logarithmic. The measured errors follow the `cond × eps` lines, mostly "
            "from below; an error of 1 means the answer is noise."
        ),
    )


@app.cell
def _(gui, n, seed, topic):
    gui.demo(topic.inverses, gui.facts(gui.run(topic.inverses, n=n.value, seed=seed.value)))


@app.cell
def _(mo):
    degrees = mo.ui.slider(0, 360, step=15, value=90, label="angle (degrees)", show_value=True)
    power = mo.ui.slider(1, 8, value=3, label="power", show_value=True)
    mo.hstack([degrees, power], justify="start", gap=2)
    return degrees, power


@app.cell
def _(degrees, gui, mo, power, topic, viz):
    _f = gui.run(topic.matrix_functions, degrees=float(degrees.value), power=power.value)
    gui.demo(
        topic.matrix_functions,
        mo.vstack(
            [
                gui.figure(
                    viz.tensors.xy_curves(
                        _f["outlines"], title="an outline rotated by matrix_exp(t · θ · G)"
                    )
                ),
                gui.facts({_k: _v for _k, _v in _f.items() if _k != "outlines"}),
            ]
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.products, gui.facts(gui.run(topic.products)))


@app.cell
def _(gui, topic):
    gui.demo(topic.tensor_operations, gui.facts(gui.run(topic.tensor_operations)))


@app.cell
def _(gui, n, seed, topic):
    gui.demo(
        topic.experimental_functions,
        gui.facts(gui.run(topic.experimental_functions, n=n.value, seed=seed.value)),
    )


@app.cell
def _(mo):
    batch = mo.ui.slider(1, 256, value=64, label="batch", show_value=True)
    batch
    return (batch,)


@app.cell
def _(batch, gui, topic):
    gui.demo(topic.batched, gui.facts(gui.run(topic.batched, batch=batch.value)))


@app.cell
def _(mo):
    rank = mo.ui.slider(1, 64, value=8, label="rank", show_value=True)
    rank
    return (rank,)


@app.cell
def _(gui, mo, rank, topic, viz):
    _i = gui.run(topic.low_rank_image, rank=rank.value)
    gui.demo(
        topic.low_rank_image,
        mo.vstack(
            [
                gui.figure(viz.tensors.low_rank_figure(_i)),
                gui.facts({_k: _v for _k, _v in _i.items() if not hasattr(_v, "shape")}),
            ]
        ),
        note=(
            "Move the rank slider. The rectangle and the smooth wave appear at once (rank 1 "
            "each); the disc and above all the diagonal stripe need many more terms."
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.blas_products, gui.table(gui.run(topic.blas_products)))


@app.cell
def _(gui, topic):
    gui.demo(topic.lapack_and_lowrank, gui.facts(gui.run(topic.lapack_and_lowrank)))


@app.cell
def _(mo):
    grid_points = mo.ui.slider(3, 65, step=2, value=11, label="sample points", show_value=True)
    grid_points
    return (grid_points,)


@app.cell
def _(grid_points, gui, mo, topic, viz):
    _t = gui.run(topic.integration, points=grid_points.value)
    gui.demo(
        topic.integration,
        mo.vstack(
            [
                gui.figure(
                    viz.tensors.line_panels(
                        [
                            {
                                "x": _t["x"],
                                "series": {
                                    "sin(x)": _t["sin(x)"],
                                    "exact integral 1 - cos(x)": _t[
                                        "exact running integral 1 - cos(x)"
                                    ],
                                },
                                "scatter": {
                                    "cumulative_trapezoid": (
                                        _t["x"][1:],
                                        _t["cumulative_trapezoid(sin(x), x)"],
                                    )
                                },
                                "markers": True,
                                "xlabel": "x",
                            },
                            {
                                "x": list(_t["error by number of points"]),
                                "series": {
                                    "|trapezoid - 2|": list(
                                        _t["error by number of points"].values()
                                    )
                                },
                                "logx": True,
                                "logy": True,
                                "markers": True,
                                "xlabel": "number of sample points",
                                "title": "error falls 4× when the points double",
                            },
                        ]
                    )
                ),
                gui.facts({_k: _v for _k, _v in _t.items() if not hasattr(_v, "shape")}),
            ]
        ),
    )


if __name__ == "__main__":
    app.run()
