import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/42 · Multiprocessing and futures",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t42_multiprocessing as topic

    return gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    mo.md(
        "Demos that start processes wait for a button: every spawned worker is a fresh "
        "Python that has to import torch, which takes a few seconds. The worker functions "
        "are top-level functions of the topic module, which is what `spawn` requires."
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.sharing_strategies, gui.facts(gui.run(topic.sharing_strategies)))


@app.cell
def _(mo):
    sm_n = mo.ui.slider(2, 12, value=6, label="elements", show_value=True)
    sm_n
    return (sm_n,)


@app.cell
def _(gui, sm_n, topic):
    gui.demo(
        topic.shared_memory_tensor, gui.facts(gui.run(topic.shared_memory_tensor, n=sm_n.value))
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.start_methods,
        gui.table(gui.run(topic.start_methods)),
        note="Every process this project starts uses the `spawn` context, the one start method that exists on all platforms and is safe with CUDA.",
    )


@app.cell
def _(gui, mo):
    sbp_n = mo.ui.slider(2, 10, value=5, label="elements", show_value=True)
    sbp_button = gui.run_button("Start a child process")
    mo.hstack([sbp_n, sbp_button], justify="start", gap=2)
    return sbp_button, sbp_n


@app.cell
def _(gui, mo, sbp_button, sbp_n, topic):
    _diagram = mo.mermaid(
        "flowchart LR\n"
        '    P["parent<br/>tensor = zeros(n)"] -- "queue.put(tensor)<br/>only a handle travels" --> C["child<br/>tensor += 1"]\n'
        '    P --- S[("shared memory<br/>segment")]\n'
        "    C --- S"
    )
    _out = (
        gui.facts(gui.run(topic.shared_between_processes, n=sbp_n.value))
        if sbp_button.value
        else mo.md("*Press the button to run this demo.*")
    )
    gui.demo(
        topic.shared_between_processes,
        mo.vstack([_diagram, _out]),
        note="The parent creates zeros and never writes to them. The ones it reads at the end were written by the child.",
    )


@app.cell
def _(gui, mo):
    sp_nprocs = mo.ui.slider(1, 4, value=2, label="processes", show_value=True)
    sp_error = mo.ui.switch(value=True, label="also show a failing worker")
    sp_button = gui.run_button("Spawn workers")
    mo.hstack([sp_nprocs, sp_error, sp_button], justify="start", gap=2)
    return sp_button, sp_error, sp_nprocs


@app.cell
def _(gui, mo, sp_button, sp_error, sp_nprocs, topic):
    _out = (
        gui.facts(gui.run(topic.spawn_and_join, nprocs=sp_nprocs.value, show_error=sp_error.value))
        if sp_button.value
        else mo.md("*Press the button to run this demo.*")
    )
    gui.demo(topic.spawn_and_join, _out)


@app.cell
def _(gui, mo):
    hw_processes = mo.ui.slider(1, 4, value=2, label="processes", show_value=True)
    hw_steps = mo.ui.slider(10, 200, step=10, value=60, label="steps per process", show_value=True)
    hw_lr = mo.ui.dropdown({"0.01": 0.01, "0.1": 0.1, "0.5": 0.5}, value="0.1", label="lr")
    hw_button = gui.run_button("Train with Hogwild")
    mo.hstack([hw_processes, hw_steps, hw_lr, hw_button], justify="start", gap=2)
    return hw_button, hw_lr, hw_processes, hw_steps


@app.cell
def _(gui, hw_button, hw_lr, hw_processes, hw_steps, mo, topic, viz):
    def _render(_records):
        _workers = sorted({_s["process"] for _s in _records if _s["process"] >= 0})
        _curves = {
            f"process {_w}": [_s["loss"] for _s in _records if _s["process"] == _w]
            for _w in _workers
        }
        _summary = [_s for _s in _records if _s["process"] == -1]
        _parts = [
            gui.figure(
                viz.line_chart(
                    _curves,
                    xlabel="step of that process",
                    ylabel="loss on its batch",
                    title="one shared model, trained by every process",
                )
            )
        ]
        if _summary:
            _parts.append(
                gui.facts({_k: _v for _k, _v in _summary[0].items() if _k.startswith("pa")})
            )
        return mo.vstack(_parts)

    if hw_button.value:
        _records = gui.live(
            topic.hogwild_training(
                processes=hw_processes.value, steps=hw_steps.value, lr=hw_lr.value
            ),
            _render,
            every=10,
            title="Hogwild training",
        )
        _out = _render(_records)
    else:
        _out = mo.md("*Press the button to run this demo.*")
    gui.demo(
        topic.hogwild_training,
        _out,
        note="Each curve is one worker's loss on its own mini-batches. All of them fall together because all of them update the same weights; the parent's loss, which it only evaluates, falls too.",
    )


@app.cell
def _(mo):
    pf_processes = mo.ui.slider(1, 16, value=4, label="worker processes", show_value=True)
    pf_processes
    return (pf_processes,)


@app.cell
def _(gui, pf_processes, topic):
    gui.demo(
        topic.multiprocessing_pitfalls,
        gui.table(gui.run(topic.multiprocessing_pitfalls, processes=pf_processes.value)),
    )


@app.cell
def _(mo):
    fb_value = mo.ui.number(-100, 100, value=41, label="value to set")
    fb_delay = mo.ui.slider(
        0.0, 0.5, step=0.05, value=0.05, label="delay of the other thread (s)", show_value=True
    )
    mo.hstack([fb_value, fb_delay], justify="start", gap=2)
    return fb_delay, fb_value


@app.cell
def _(fb_delay, fb_value, gui, mo, topic):
    _diagram = mo.mermaid(
        "flowchart LR\n"
        '    F["future"] -- "then(f + 1)" --> G["plus_one"]\n'
        '    F -- "add_done_callback" --> S["seen.append"]\n'
        '    R["set_result(value)"] --> F'
    )
    gui.demo(
        topic.future_basics,
        mo.vstack(
            [
                _diagram,
                gui.facts(
                    gui.run(topic.future_basics, value=float(fb_value.value), delay=fb_delay.value)
                ),
            ]
        ),
    )


@app.cell
def _(mo):
    fg_count = mo.ui.slider(1, 6, value=3, label="futures", show_value=True)
    fg_count
    return (fg_count,)


@app.cell
def _(fg_count, gui, topic):
    gui.demo(
        topic.future_groups,
        gui.facts(gui.run(topic.future_groups, count=fg_count.value)),
        note="`combined.done()` turns True only after the last future was completed.",
    )


if __name__ == "__main__":
    app.run()
