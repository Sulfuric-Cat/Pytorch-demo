import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/40 · Benchmarking, threads and backends",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t40_benchmark_backends as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    nt_size = mo.ui.slider(64, 512, step=64, value=256, label="matrix size", show_value=True)
    nt_repeats = mo.ui.slider(5, 50, step=5, value=20, label="naive repeats", show_value=True)
    mo.hstack([nt_size, nt_repeats], justify="start", gap=2)
    return nt_repeats, nt_size


@app.cell
def _(gui, nt_repeats, nt_size, topic):
    gui.demo(
        topic.naive_timing,
        gui.facts(gui.run(topic.naive_timing, size=nt_size.value, repeats=nt_repeats.value)),
        note="All numbers are microseconds on this machine right now; run it twice and they move. The point is what each method controls, not which number is smaller.",
    )


@app.cell
def _(mo):
    tm_size = mo.ui.slider(32, 256, step=32, value=128, label="matrix size", show_value=True)
    tm_number = mo.ui.slider(50, 1000, step=50, value=200, label="timeit number", show_value=True)
    mo.hstack([tm_size, tm_number], justify="start", gap=2)
    return tm_number, tm_size


@app.cell
def _(gui, mo, tm_number, tm_size, topic, viz):
    _r = gui.run(topic.timer_methods, size=tm_size.value, number=tm_number.value)
    gui.demo(
        topic.timer_methods,
        mo.vstack(
            [
                gui.figure(
                    viz.perf.interval_chart(
                        _r["rows"],
                        mid="median us",
                        low="q25 us",
                        high="q75 us",
                        xlabel="time per run (µs): dot = median, line = middle half of the measurements",
                    )
                ),
                gui.table(_r["rows"]),
                mo.md("**`repr(measurement)`**"),
                mo.plain_text(_r["repr"]),
            ]
        ),
        note="`timeit` returns a single measurement, so it has no spread to draw. The two autorange methods show how much the timing wobbles.",
    )


@app.cell
def _(mo):
    cmp_small = mo.ui.slider(8, 64, step=8, value=32, label="small n", show_value=True)
    cmp_large = mo.ui.slider(128, 512, step=64, value=256, label="large n", show_value=True)
    cmp_color = mo.ui.switch(value=False, label="colorize()")
    mo.hstack([cmp_small, cmp_large, cmp_color], justify="start", gap=2)
    return cmp_color, cmp_large, cmp_small


@app.cell
def _(cmp_color, cmp_large, cmp_small, gui, mo, topic):
    _r = gui.run(
        topic.compare_table,
        small=cmp_small.value,
        large=cmp_large.value,
        colorize=cmp_color.value,
    )
    gui.demo(
        topic.compare_table,
        mo.vstack(
            [
                mo.plain_text(_r["table"]),
                gui.facts({"contains ANSI color codes": _r["contains ANSI color codes"]}),
                mo.accordion({"Every measurement": gui.table(_r["rows"])}),
            ]
        ),
        note="`colorize()` only adds terminal escape codes; they are stripped here, the switch shows that they were there.",
    )


@app.cell
def _(mo):
    fz_samples = mo.ui.slider(4, 40, step=4, value=12, label="samples", show_value=True)
    fz_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([fz_samples, fz_seed], justify="start", gap=2)
    return fz_samples, fz_seed


@app.cell
def _(fz_samples, fz_seed, gui, mo, topic, viz):
    _r = gui.run(topic.fuzzed_benchmark, samples=fz_samples.value, seed=fz_seed.value)
    _points = {
        _name: [
            (_row["elements"], _row["median us"])
            for _row in _r["rows"]
            if _row["contiguous"] is _flag
        ]
        for _name, _flag in (("contiguous", True), ("not contiguous", False))
    }
    gui.demo(
        topic.fuzzed_benchmark,
        mo.vstack(
            [
                gui.figure(
                    viz.perf.scatter_chart(
                        {_k: _v for _k, _v in _points.items() if _v},
                        xlabel="elements",
                        ylabel="median time of x.exp() (µs)",
                        logx=True,
                        logy=True,
                    )
                ),
                gui.table(_r["rows"]),
                gui.facts({"dict distributions": _r["dict distributions"]}),
            ]
        ),
        note="Each point is one randomly drawn tensor. Change the seed for another draw.",
    )


@app.cell
def _(gui, mo):
    cg_button = gui.run_button("Run under valgrind (about a minute)")
    mo.hstack([cg_button], justify="start")
    return (cg_button,)


@app.cell
def _(Unavailable, cg_button, gui, mo, topic):
    def _callgrind():
        _r = gui.run(topic.callgrind_counts, run=bool(cg_button.value))
        if isinstance(_r, Unavailable):
            return _r
        if "top functions" not in _r:
            return mo.vstack([mo.md("*Press the button to run this demo.*"), gui.facts(_r)])
        return mo.vstack(
            [
                gui.facts({_k: _v for _k, _v in _r.items() if _k != "top functions"}),
                gui.table(_r["top functions"]),
            ]
        )

    gui.demo(topic.callgrind_counts, _callgrind())


@app.cell
def _(gui, topic):
    gui.demo(topic.thread_settings, gui.facts(gui.run(topic.thread_settings)))


@app.cell
def _(mo):
    ts_size = mo.ui.slider(64, 768, step=64, value=384, label="matrix size", show_value=True)
    ts_threads = mo.ui.slider(1, 8, value=4, label="max threads", show_value=True)
    mo.hstack([ts_size, ts_threads], justify="start", gap=2)
    return ts_size, ts_threads


@app.cell
def _(gui, mo, topic, ts_size, ts_threads, viz):
    _r = gui.run(topic.thread_scaling, size=ts_size.value, max_threads=ts_threads.value)
    gui.demo(
        topic.thread_scaling,
        mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(
                        {
                            f"{_row['threads']} thread"
                            + ("s" if _row["threads"] > 1 else ""): _row["median us"]
                            for _row in _r["rows"]
                        },
                        ylabel="median time per x @ x (µs)",
                    )
                ),
                gui.table(_r["rows"]),
                gui.facts({"threads after the demo": _r["threads after the demo"]}),
            ]
        ),
        note="Lower is faster. Try a small matrix: the threads then cost more than they save. The slider cannot exceed the cores this machine has.",
    )


@app.cell
def _(gui, mo, topic):
    _r = gui.run(topic.build_config)
    gui.demo(
        topic.build_config,
        mo.vstack(
            [
                mo.md("**Libraries**\n\n" + "\n".join(f"- {_line}" for _line in _r["libraries"])),
                mo.md("**Parallelism (`parallel_info`)**"),
                gui.facts(_r["parallel"]),
                mo.accordion(
                    {"Build settings": gui.facts(_r["settings"] | {"CXX_COMPILER": _r["compiler"]})}
                ),
            ]
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.cpu_backends, gui.table(gui.run(topic.cpu_backends)))


@app.cell
def _(mo):
    bs_size = mo.ui.slider(
        16, 256, step=16, value=64, label="matmul size for mkl.verbose", show_value=True
    )
    bs_size
    return (bs_size,)


@app.cell
def _(bs_size, gui, mo, topic):
    _r = gui.run(topic.backend_switches, size=bs_size.value)
    _verbose = {_k: _v for _k, _v in _r.items() if _k.endswith("verbose lines")}
    gui.demo(
        topic.backend_switches,
        mo.vstack(
            [
                gui.facts({_k: _v for _k, _v in _r.items() if _k not in _verbose}),
                *[
                    mo.vstack(
                        [mo.md(f"**{_k}**"), mo.plain_text("\n".join(_v) or "(nothing captured)")]
                    )
                    for _k, _v in _verbose.items()
                ],
            ]
        ),
        note="The `SGEMM(N,N,n,n,n,...)` line is oneMKL reporting the single-precision matrix product it ran, with its size and thread count.",
    )


@app.cell
def _(mo):
    es_n = mo.ui.slider(100, 800, step=100, value=400, label="n", show_value=True)
    es_strategy = mo.ui.dropdown(["auto", "greedy", "optimal"], value="auto", label="strategy")
    mo.hstack([es_n, es_strategy], justify="start", gap=2)
    return es_n, es_strategy


@app.cell
def _(es_n, es_strategy, gui, mo, topic, viz):
    _r = gui.run(topic.einsum_path, n=es_n.value, strategy=es_strategy.value)
    gui.demo(
        topic.einsum_path,
        mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(
                        {
                            "path search on": _r["median us, path search on"],
                            "left to right": _r["median us, left to right"],
                        },
                        ylabel="median time (µs)",
                    )
                ),
                gui.facts(_r),
            ]
        ),
        note="The path `[(1, 2), (0, 1)]` means: first contract operands 1 and 2 (the narrow end), then the result with operand 0.",
    )


@app.cell
def _(gui, mo, topic):
    _r = gui.run(topic.python_native_backend)
    gui.demo(
        topic.python_native_backend,
        mo.vstack(
            [gui.table(_r["dsls"]), gui.facts({_k: _v for _k, _v in _r.items() if _k != "dsls"})]
        ),
        note="On a CPU-only machine no DSL is available and none has registered operators; the switches still work and are shown changing state.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.gpu_backend_flags, gui.table(gui.run(topic.gpu_backend_flags)))


@app.cell
def _(gui, topic):
    gui.demo(topic.precision_switches, gui.facts(gui.run(topic.precision_switches)))


@app.cell
def _(mo):
    env_group = mo.ui.dropdown(
        ["all", "threading", "cuda", "mps", "debugging", "misc"], value="all", label="group"
    )
    env_group
    return (env_group,)


@app.cell
def _(env_group, gui, topic):
    gui.demo(
        topic.environment_variables,
        gui.table(gui.run(topic.environment_variables, group=env_group.value), page_size=25),
    )


@app.cell
def _(gui, mo, topic):
    _r = gui.run(topic.xeon_launcher)
    gui.demo(
        topic.xeon_launcher,
        mo.vstack(
            [
                gui.facts({_k: _v for _k, _v in _r.items() if _k != "options"}),
                gui.table(_r["options"], page_size=25),
            ]
        ),
    )


@app.cell
def _(gui, mo):
    ce_button = gui.run_button("Collect the environment report")
    mo.hstack([ce_button], justify="start")
    return (ce_button,)


@app.cell
def _(ce_button, gui, mo, topic):
    _out = (
        gui.facts(gui.run(topic.environment_report))
        if ce_button.value
        else mo.md("*Press the button to run this demo.*")
    )
    gui.demo(topic.environment_report, _out)


if __name__ == "__main__":
    app.run()
