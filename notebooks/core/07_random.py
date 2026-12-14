import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/07 · Random numbers and reproducibility",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t07_random as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    gen_seed = mo.ui.number(0, 9999, value=42, label="seed")
    gen_n = mo.ui.slider(1, 8, value=4, label="numbers per draw", show_value=True)
    mo.hstack([gen_seed, gen_n], justify="start", gap=2)
    return gen_n, gen_seed


@app.cell
def _(gen_n, gen_seed, gui, topic):
    gui.demo(
        topic.generator_basics,
        gui.facts(gui.run(topic.generator_basics, seed=gen_seed.value, n=gen_n.value)),
        note="Change the seed: every draw changes, but the replay and the twin still match.",
    )


@app.cell
def _(mo):
    global_seed = mo.ui.number(0, 9999, value=0, label="seed")
    global_seed
    return (global_seed,)


@app.cell
def _(global_seed, gui, topic):
    gui.demo(
        topic.global_rng,
        gui.facts(gui.run(topic.global_rng, seed=global_seed.value)),
        note="Compare the first row with *after one extra rand(1)*: the same numbers, shifted by one.",
    )


@app.cell
def _(global_seed, gui, topic):
    gui.demo(
        topic.fork_rng_isolation,
        gui.facts(gui.run(topic.fork_rng_isolation, seed=global_seed.value)),
    )


@app.cell
def _(mo):
    sample_n = mo.ui.slider(
        200, 20000, step=200, value=5000, label="samples per panel", show_value=True
    )
    sample_seed = mo.ui.number(0, 9999, value=0, label="seed")
    mo.hstack([sample_n, sample_seed], justify="start", gap=2)
    return sample_n, sample_seed


@app.cell
def _(gui, sample_n, sample_seed, topic, viz):
    gui.demo(
        topic.sampler_gallery,
        gui.figure(
            viz.numerics.histogram_grid(
                gui.run(topic.sampler_gallery, n=sample_n.value, seed=sample_seed.value), columns=3
            )
        ),
        note="Each panel is the histogram of one call. Fewer samples make the shapes ragged.",
    )


@app.cell
def _(gui, sample_n, sample_seed, topic, viz):
    gui.demo(
        topic.inplace_sampler_gallery,
        gui.figure(
            viz.numerics.histogram_grid(
                gui.run(topic.inplace_sampler_gallery, n=sample_n.value, seed=sample_seed.value),
                columns=3,
            )
        ),
        note="Uses the sliders above. The Cauchy panel is cut at its 1st and 99th percentile.",
    )


@app.cell
def _(mo):
    pick_count = mo.ui.slider(1, 5, value=2, label="num_samples", show_value=True)
    pick_replace = mo.ui.switch(value=False, label="replacement")
    mo.hstack([pick_count, pick_replace], justify="start", gap=2)
    return pick_count, pick_replace


@app.cell
def _(gui, pick_count, pick_replace, topic):
    gui.demo(
        topic.index_sampling,
        gui.facts(
            gui.run(
                topic.index_sampling,
                num_samples=pick_count.value,
                replacement=pick_replace.value,
            )
        ),
        note=(
            "Without replacement the overall frequencies drift away from `probs`. "
            "Set `num_samples` to 5 without replacement to see index 4 appear."
        ),
    )


@app.cell
def _(mo):
    sobol_n = mo.ui.dropdown(["16", "64", "256", "1024"], value="256", label="points")
    sobol_scramble = mo.ui.switch(value=True, label="scramble")
    sobol_seed = mo.ui.number(0, 9999, value=0, label="seed")
    mo.hstack([sobol_n, sobol_scramble, sobol_seed], justify="start", gap=2)
    return sobol_n, sobol_scramble, sobol_seed


@app.cell
def _(Unavailable, gui, mo, sobol_n, sobol_scramble, sobol_seed, topic, viz):
    _r = gui.run(
        topic.sobol_vs_uniform,
        n=int(sobol_n.value),
        scramble=sobol_scramble.value,
        seed=sobol_seed.value,
    )
    if isinstance(_r, Unavailable):
        _out = _r
    else:
        _disc = _r["L2-star discrepancy (lower = more even)"]
        _out = mo.vstack(
            [
                gui.figure(
                    viz.numerics.point_clouds(
                        {"torch.rand": _r["uniform"], "SobolEngine": _r["sobol"]},
                        subtitles={
                            "torch.rand": f"discrepancy {_disc['uniform']:.4f}",
                            "SobolEngine": f"discrepancy {_disc['sobol']:.4f}",
                        },
                    )
                ),
                gui.facts(
                    {
                        _k: _v
                        for _k, _v in _r.items()
                        if _k not in ("uniform", "sobol", "L2-star discrepancy (lower = more even)")
                    }
                ),
            ]
        )
    gui.demo(
        topic.sobol_vs_uniform,
        _out,
        note="Shaded cells of the 8×8 grid contain no point. Random points leave holes; Sobol points do not.",
    )


@app.cell
def _(mo):
    qmc_dim = mo.ui.slider(1, 12, value=5, label="dimension", show_value=True)
    qmc_power = mo.ui.slider(8, 14, value=12, label="largest n = 2^", show_value=True)
    mo.hstack([qmc_dim, qmc_power], justify="start", gap=2)
    return qmc_dim, qmc_power


@app.cell
def _(Unavailable, gui, qmc_dim, qmc_power, topic, viz):
    _r = gui.run(topic.sobol_integration, max_power=qmc_power.value, dimension=qmc_dim.value)
    gui.demo(
        topic.sobol_integration,
        _r
        if isinstance(_r, Unavailable)
        else gui.figure(
            viz.numerics.loglog_chart(
                _r["rms error"],
                _r["n"],
                xlabel="number of points n",
                ylabel="RMS error of the integral",
                reference_slopes={"slope −1/2": -0.5, "slope −1": -1.0},
            )
        ),
        note="Both axes are logarithmic, so a power law is a straight line. The dashed guides start at the first uniform error.",
    )


@app.cell
def _(mo):
    repro_seed = mo.ui.number(0, 9999, value=0, label="seed")
    repro_seed
    return (repro_seed,)


@app.cell
def _(gui, repro_seed, topic):
    gui.demo(
        topic.reproducibility, gui.facts(gui.run(topic.reproducibility, seed=repro_seed.value))
    )


@app.cell
def _(gui, mo):
    worker_count = mo.ui.slider(1, 4, value=2, label="num_workers", show_value=True)
    worker_seed = mo.ui.number(0, 9999, value=0, label="loader seed")
    # Starting worker processes takes a second or more where they are spawned (Windows, macOS).
    worker_button = gui.run_button("Start the workers")
    mo.hstack([worker_count, worker_seed, worker_button], justify="start", gap=2)
    return worker_button, worker_count, worker_seed


@app.cell
def _(Unavailable, gui, mo, topic, worker_button, worker_count, worker_seed):
    if worker_button.value:
        _r = gui.run(
            topic.dataloader_worker_seeds, num_workers=worker_count.value, seed=worker_seed.value
        )
        _out = (
            _r
            if isinstance(_r, Unavailable)
            else mo.vstack(
                [
                    gui.table(_r["items"]),
                    gui.facts({_k: _v for _k, _v in _r.items() if _k != "items"}),
                ]
            )
        )
    else:
        _out = mo.md("*Press the button to run this demo.*")
    gui.demo(topic.dataloader_worker_seeds, _out)


@app.cell
def _(Unavailable, gui, mo, topic):
    _r = gui.run(topic.deterministic_algorithms)
    if isinstance(_r, Unavailable):
        _out = _r
    else:
        _modes = [{"mode": _k, **_v} for _k, _v in _r["set_deterministic_debug_mode"].items()]
        _out = mo.vstack(
            [
                gui.facts(
                    {_k: _v for _k, _v in _r.items() if _k != "set_deterministic_debug_mode"}
                ),
                mo.md("**torch.set_deterministic_debug_mode(mode)**"),
                gui.table(_modes),
            ]
        )
    gui.demo(
        topic.deterministic_algorithms,
        _out,
        note="The flag is switched on, probed and restored inside the demo, so the rest of the notebook is unaffected.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.uninitialized_memory, gui.facts(gui.run(topic.uninitialized_memory)))


if __name__ == "__main__":
    app.run()
