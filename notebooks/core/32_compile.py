import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="core/32 · torch.compile")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t32_compile as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    n = mo.ui.slider(2, 8, value=4, label="n", show_value=True)
    scale = mo.ui.slider(1.0, 5.0, step=0.5, value=2.0, label="scale", show_value=True)
    level = mo.ui.dropdown(
        ["dynamo (torch level)", "aten (after AOTAutograd)"],
        value="dynamo (torch level)",
        label="graph to draw",
    )
    mo.hstack([n, scale, level], justify="start", gap=2)
    return level, n, scale


@app.cell
def _(gui, level, mo, n, scale, topic, viz):
    _r = gui.run(topic.captured_graph, n=n.value, scale=scale.value)
    _key = "dynamo" if level.value.startswith("dynamo") else "aten"
    gui.demo(
        topic.captured_graph,
        mo.vstack(
            [
                mo.mermaid(viz.compiler.fx_mermaid(_r[f"{_key} nodes"])),
                mo.md(f"**{_key} graph as code**"),
                mo.plain_text(_r[f"{_key} code"]),
                gui.facts(
                    {"scale is a constant in the graph": _r["constant in graph"]}
                    | _r["outputs equal eager"]
                ),
            ]
        ),
        note="Rounded nodes are inputs and the output; the rest are the calls that were recorded. "
        "Change `scale`: the Python number is baked into the graph.",
    )


@app.cell
def _(mo):
    dynamic = mo.ui.dropdown(["None", "True", "False"], value="None", label="dynamic")
    dynamic
    return (dynamic,)


@app.cell
def _(dynamic, gui, topic):
    gui.demo(
        topic.recompilation_log,
        gui.table(gui.run(topic.recompilation_log, dynamic=dynamic.value)),
        note="Each row is one call. A changed size, dtype or Python number fails a guard and "
        "compiles again; with the default `dynamic=None` the second compile makes the changed "
        "thing symbolic, so later changes reuse it.",
    )


@app.cell
def _(mo):
    first = mo.ui.slider(4, 40, step=2, value=10, label="first size", show_value=True)
    calls = mo.ui.slider(2, 8, value=4, label="calls", show_value=True)
    mo.hstack([first, calls], justify="start", gap=2)
    return calls, first


@app.cell
def _(calls, first, gui, mo, topic, viz):
    _r = gui.run(topic.dynamic_shape_strategies, first=first.value, calls=calls.value)
    gui.demo(
        topic.dynamic_shape_strategies,
        mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(
                        _r["compilations"],
                        ylabel="compilations",
                        title=f"sizes {_r['sizes']}",
                        horizontal=True,
                    )
                ),
                mo.md("**`mark_dynamic` on code that branches on the exact size**"),
                mo.plain_text(_r["mark_dynamic on specializing code"]),
            ]
        ),
    )


@app.cell
def _(mo):
    limit = mo.ui.slider(1, 6, value=3, label="recompile_limit", show_value=True)
    limit_calls = mo.ui.slider(3, 10, value=7, label="calls", show_value=True)
    mo.hstack([limit, limit_calls], justify="start", gap=2)
    return limit, limit_calls


@app.cell
def _(gui, limit, limit_calls, mo, topic):
    _r = gui.run(topic.recompile_limit, limit=limit.value, calls=limit_calls.value)
    gui.demo(
        topic.recompile_limit,
        mo.vstack(
            [
                gui.table(_r["calls"]),
                gui.facts({"global default limit": _r["global default limit"]}),
                mo.plain_text(_r["warning"]),
            ]
        ),
        note="Once the limit is reached the count stops growing: later sizes run as plain Python.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.stances, gui.table(gui.run(topic.stances)))


@app.cell
def _(gui, mo, topic):
    _r = gui.run(topic.graph_breaks)
    gui.demo(
        topic.graph_breaks,
        mo.vstack(
            [
                gui.table(_r["explain"]),
                mo.md("**The same break under `fullgraph=True`**"),
                mo.plain_text(_r["fullgraph=True error"]),
            ]
        ),
        note="Two graphs mean the function was cut in two with Python running in between.",
    )


@app.cell
def _(gui, mo, topic):
    _r = gui.run(topic.backends_and_flags)
    _flags = _r["flags (is_compiling, is_dynamo_compiling, is_exporting)"]
    gui.demo(
        topic.backends_and_flags,
        mo.vstack(
            [
                gui.facts({k: v for k, v in _r.items() if not isinstance(v, dict)}),
                mo.md("**is_compiling, is_dynamo_compiling, is_exporting**"),
                gui.facts(_flags),
                mo.md("**What each `mode` sets**"),
                gui.facts(_r["modes"]),
            ]
        ),
    )


@app.cell
def _(gui, mo, topic):
    _r = gui.run(topic.tracing_controls)
    gui.demo(
        topic.tracing_controls,
        mo.vstack(
            [
                mo.md("**Calls recorded in each captured graph**"),
                gui.facts(_r["ops in each captured graph"]),
                gui.facts({k: v for k, v in _r.items() if not isinstance(v, dict)}),
            ]
        ),
    )


@app.cell
def _(mo):
    numpy_n = mo.ui.slider(2, 10, value=6, label="n", show_value=True)
    numpy_n
    return (numpy_n,)


@app.cell
def _(gui, mo, numpy_n, topic):
    _r = gui.run(topic.polyfills_and_numpy, n=numpy_n.value)
    gui.demo(
        topic.polyfills_and_numpy,
        mo.vstack(
            [
                gui.facts({k: v for k, v in _r.items() if k != "graph code"}),
                mo.md("**Graph of `x + zlib.adler32(b'abc') % 7`**"),
                mo.plain_text(_r["graph code"]),
            ]
        ),
    )


@app.cell
def _(mo):
    blocks = mo.ui.slider(2, 8, value=4, label="blocks", show_value=True)
    blocks
    return (blocks,)


@app.cell
def _(blocks, gui, topic):
    gui.demo(
        topic.nested_regions,
        gui.facts(gui.run(topic.nested_regions, blocks=blocks.value)),
        note="In 2.15 the first block is traced inline and every later block is a call of one "
        "shared subgraph, so adding blocks adds calls, not new graphs.",
    )


@app.cell
def _(mo):
    show_guards = mo.ui.switch(value=False, label="list every guard")
    show_guards
    return (show_guards,)


@app.cell
def _(gui, mo, show_guards, topic, viz):
    _r = gui.run(topic.guard_filters)
    _kept = {name: row["kept"] for name, row in _r["filters"].items()}
    _kept = {"no filter": len(_r["guards"])} | _kept
    gui.demo(
        topic.guard_filters,
        mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(_kept, ylabel="guards kept", horizontal=True),
                ),
                mo.md("**Change `model.k` after compiling**"),
                gui.table([{"guards": k} | v for k, v in _r["change a module attribute"].items()]),
                mo.md("**Change the global `SCALE` after compiling**"),
                gui.table([{"guards": k} | v for k, v in _r["change a global"].items()]),
                gui.table(_r["guards"], page_size=40) if show_guards.value else mo.md(""),
            ]
        ),
        note="Fewer guards are cheaper to check on every call, and a dropped guard is a change "
        "the compiled code will not notice: the last column turns False.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.module_or_function, gui.facts(gui.run(topic.module_or_function)))


@app.cell
def _(mo):
    artifact = mo.ui.dropdown(
        ["graph_code", "guards", "recompiles", "graph_breaks", "bytecode", "aot_graphs"],
        value="graph_code",
        label="artifact",
    )
    artifact
    return (artifact,)


@app.cell
def _(Unavailable, artifact, gui, mo, topic):
    _r = gui.run(topic.compile_logs, artifact=artifact.value)
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [gui.facts({k: v for k, v in _r.items() if k != "log"}), mo.plain_text(_r["log"])]
        )
    )
    gui.demo(topic.compile_logs, _out)


@app.cell
def _(mo):
    aot_backend = mo.ui.dropdown(["eager", "aot_eager", "inductor"], value="eager", label="backend")
    aot_backend
    return (aot_backend,)


@app.cell
def _(aot_backend, gui, topic):
    _r = gui.run(topic.aot_compile_roundtrip, backend=aot_backend.value)
    gui.demo(
        topic.aot_compile_roundtrip,
        _r if not isinstance(_r, dict) else gui.facts(_r),
        note="`inductor` needs a C++ compiler and takes a few seconds.",
    )


@app.cell
def _(mo):
    pre_backend = mo.ui.dropdown(["eager", "inductor"], value="eager", label="backend")
    pre_backend
    return (pre_backend,)


@app.cell
def _(gui, mo, pre_backend, topic):
    _r = gui.run(topic.precompile_roundtrip, backend=pre_backend.value)
    _out = (
        mo.vstack(
            [
                gui.facts({k: v for k, v in _r.items() if k != "artifact head"}),
                mo.md("**First lines of the artifact**"),
                mo.plain_text(_r["artifact head"]),
            ]
        )
        if isinstance(_r, dict)
        else _r
    )
    gui.demo(topic.precompile_roundtrip, _out)


@app.cell
def _(gui, mo):
    elements = mo.ui.slider(
        20_000, 1_000_000, step=20_000, value=200_000, label="elements", show_value=True
    )
    batch = mo.ui.slider(1, 256, value=64, label="MLP batch", show_value=True)
    mode = mo.ui.dropdown(
        ["default", "reduce-overhead", "max-autotune-no-cudagraphs", "max-autotune"],
        value="default",
        label="mode",
    )
    # Compiling takes seconds, so this waits for the button.
    speed_button = gui.run_button("Compile and time")
    mo.hstack([elements, batch, mode, speed_button], justify="start", gap=2)
    return batch, elements, mode, speed_button


@app.cell
def _(batch, elements, gui, mo, mode, speed_button, topic, viz):
    def _speed():
        result = gui.run(
            topic.eager_vs_inductor, elements=elements.value, batch=batch.value, mode=mode.value
        )
        if not isinstance(result, dict):
            return result
        return mo.vstack(
            [
                gui.figure(
                    viz.compiler.grouped_bars(
                        result["milliseconds per call (best of repeats)"],
                        ylabel="milliseconds per call",
                        title=f"{result['device']}, mode={result['mode']} (lower is better)",
                    )
                ),
                mo.md("**Seconds for the first compiled call (tracing + code generation)**"),
                gui.facts(result["seconds for the first compiled call"]),
                gui.facts(result["outputs equal eager"]),
            ]
        )

    gui.demo(
        topic.eager_vs_inductor,
        _speed() if speed_button.value else mo.md("*Press the button to run this demo.*"),
        note="Timings on a shared machine are noisy; read the bars as rough sizes. Fusing a chain "
        "of pointwise operations usually helps on CPU, while an MLP is dominated by matrix "
        "products that were already optimized.",
    )


@app.cell
def _(gui, mo):
    code_button = gui.run_button("Show generated code")
    cache_button = gui.run_button("Save and reload caches")
    cuda_button = gui.run_button("Run CUDA graph steps")
    mo.hstack([code_button, cache_button, cuda_button], justify="start", gap=2)
    return cache_button, code_button, cuda_button


@app.cell
def _(code_button, gui, mo, topic):
    def _code():
        result = gui.run(topic.generated_code)
        if not isinstance(result, dict):
            return result
        return mo.vstack(
            [
                gui.facts({k: v for k, v in result.items() if k != "kernel source"}),
                mo.plain_text(result["kernel source"]),
            ]
        )

    gui.demo(
        topic.generated_code,
        _code() if code_button.value else mo.md("*Press the button to run this demo.*"),
    )


@app.cell
def _(cache_button, gui, mo, topic):
    def _cache():
        result = gui.run(topic.cache_artifacts)
        return gui.facts(result) if isinstance(result, dict) else result

    gui.demo(
        topic.cache_artifacts,
        _cache() if cache_button.value else mo.md("*Press the button to run this demo.*"),
    )


@app.cell
def _(cuda_button, gui, mo, topic):
    def _cuda():
        result = gui.run(topic.cudagraph_steps)
        return gui.facts(result) if isinstance(result, dict) else result

    gui.demo(
        topic.cudagraph_steps,
        _cuda() if cuda_button.value else mo.md("*Press the button to run this demo.*"),
    )


if __name__ == "__main__":
    app.run()
