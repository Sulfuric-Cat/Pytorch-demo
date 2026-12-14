import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/41 · Accelerators and device memory",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t41_accelerators as topic
    from torch_tour.env import Unavailable, available_devices

    return Unavailable, available_devices, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui, mo):
    mo.vstack(
        [
            mo.md(
                "Most of this topic needs a GPU. On a machine without one, each of those demos "
                "shows its code and the reason it was skipped; the queries, `torch.cpu`, "
                "streams and the training pattern run everywhere."
            ),
            mo.accordion({"What this machine offers": gui.environment()}),
        ]
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.accelerator_queries,
        gui.table(gui.run(topic.accelerator_queries)),
        note="The first four rows never raise and are what portable code branches on. The others address a device.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.cpu_module, gui.facts(gui.run(topic.cpu_module)))


@app.cell
def _(gui, mo, topic, viz):
    _r = gui.run(topic.cpu_capabilities)
    gui.demo(
        topic.cpu_capabilities,
        mo.vstack(
            [
                gui.figure(viz.perf.capability_grid(_r["families"])),
                gui.facts({_k: _v for _k, _v in _r.items() if _k != "families"}),
            ]
        ),
        note="Filled and ticked means the CPU has the instruction set. Only families of this machine's architecture are listed.",
    )


@app.cell
def _(mo):
    se_size = mo.ui.slider(64, 1024, step=64, value=256, label="matrix size", show_value=True)
    se_size
    return (se_size,)


@app.cell
def _(gui, se_size, topic):
    gui.demo(
        topic.streams_and_events,
        gui.facts(gui.run(topic.streams_and_events, size=se_size.value)),
        note="On an accelerator this reports the device time between two events; on the CPU it shows which calls are no-ops and which are refused.",
    )


@app.cell
def _(Unavailable, gui, topic):
    _r = gui.run(topic.device_index_and_stream)
    gui.demo(topic.device_index_and_stream, _r if isinstance(_r, Unavailable) else gui.facts(_r))


@app.cell
def _(mo):
    ms_megabytes = mo.ui.slider(8, 512, step=8, value=64, label="megabytes", show_value=True)
    ms_megabytes
    return (ms_megabytes,)


@app.cell
def _(Unavailable, gui, mo, ms_megabytes, topic, viz):
    _r = gui.run(topic.memory_statistics, megabytes=ms_megabytes.value)
    if isinstance(_r, Unavailable):
        _out = _r
    else:
        _steps = [_row for _row in _r if not _row["step"].startswith("memory_stats")]
        _out = mo.vstack(
            [
                gui.figure(
                    viz.perf.grouped_bars(
                        [_row["step"] for _row in _steps],
                        {
                            "allocated": [_row["allocated MiB"] for _row in _steps],
                            "reserved": [_row["reserved MiB"] for _row in _steps],
                        },
                        xlabel="MiB",
                    )
                ),
                gui.table(_r),
            ]
        )
    gui.demo(
        topic.memory_statistics,
        _out,
        note="Watch the gap between the two bars after `del`: the memory is no longer allocated but still reserved, until `empty_cache()`.",
    )


@app.cell
def _(mo):
    tsm_batch = mo.ui.slider(32, 1024, step=32, value=256, label="batch", show_value=True)
    tsm_width = mo.ui.slider(256, 4096, step=256, value=1024, label="width", show_value=True)
    mo.hstack([tsm_batch, tsm_width], justify="start", gap=2)
    return tsm_batch, tsm_width


@app.cell
def _(Unavailable, gui, mo, topic, tsm_batch, tsm_width, viz):
    _r = gui.run(topic.training_step_memory, batch=tsm_batch.value, width=tsm_width.value)
    if isinstance(_r, Unavailable):
        _out = _r
    else:
        _out = mo.vstack(
            [
                gui.figure(
                    viz.perf.grouped_bars(
                        [_row["phase"] for _row in _r],
                        {
                            "allocated now": [_row["allocated MiB"] for _row in _r],
                            "peak so far": [_row["peak MiB"] for _row in _r],
                        },
                        xlabel="MiB since the start of the step",
                    )
                ),
                gui.table(_r),
            ]
        )
    gui.demo(
        topic.training_step_memory,
        _out,
        note="The peak, not the value at the end of the step, is the number that has to fit on the device.",
    )


@app.cell
def _(Unavailable, gui, topic):
    _r = gui.run(topic.accelerator_graph)
    gui.demo(topic.accelerator_graph, _r if isinstance(_r, Unavailable) else gui.facts(_r))


@app.cell
def _(mo):
    pm_megabytes = mo.ui.slider(8, 256, step=8, value=64, label="megabytes", show_value=True)
    pm_megabytes
    return (pm_megabytes,)


@app.cell
def _(gui, pm_megabytes, topic):
    gui.demo(
        topic.pinned_memory,
        gui.facts(gui.run(topic.pinned_memory, megabytes=pm_megabytes.value)),
        note="With an accelerator, compare when each call returned with when its copy finished: only the pinned, non-blocking copy returns early.",
    )


@app.cell
def _(available_devices, gui, mo):
    dat_steps = mo.ui.slider(20, 400, step=10, value=150, label="steps", show_value=True)
    dat_device = mo.ui.dropdown(["auto", *available_devices()], value="auto", label="device")
    dat_button = gui.run_button("Train")
    mo.hstack([dat_steps, dat_device, dat_button], justify="start", gap=2)
    return dat_button, dat_device, dat_steps


@app.cell
def _(dat_button, dat_device, dat_steps, gui, mo, topic, viz):
    def _render(_records):
        return mo.vstack(
            [
                gui.figure(
                    viz.line_chart(
                        {
                            "loss": [_s["loss"] for _s in _records],
                            "accuracy": [_s["accuracy"] for _s in _records],
                        },
                        title=f"training on {_records[-1]['device']}",
                    )
                ),
                gui.facts(_records[-1]),
            ]
        )

    if dat_button.value:
        from torch_tour import tb as _tb

        _writer = _tb.make_writer(topic.TOPIC.id)
        _records = gui.live(
            topic.device_agnostic_training(
                steps=dat_steps.value, device=dat_device.value, writer=_writer
            ),
            _render,
            every=10,
            title="Training on the picked device",
        )
        _writer.close()
        _out = _render(_records)
    else:
        _out = mo.md("*Press the button to run this demo.*")
    gui.demo(topic.device_agnostic_training, _out)


@app.cell
def _(gui, topic):
    gui.demo(topic.backend_modules, gui.table(gui.run(topic.backend_modules)))


@app.cell
def _(Unavailable, gui, topic):
    _r = gui.run(topic.cuda_devices)
    gui.demo(topic.cuda_devices, _r if isinstance(_r, Unavailable) else gui.table(_r))


@app.cell
def _(Unavailable, gui, mo, topic):
    _r = gui.run(topic.cuda_memory)
    gui.demo(
        topic.cuda_memory,
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.facts({_k: _v for _k, _v in _r.items() if _k != "memory_summary()"}),
                mo.plain_text(_r["memory_summary()"]),
            ]
        ),
    )


@app.cell
def _(Unavailable, gui, topic):
    _r = gui.run(topic.cuda_streams)
    gui.demo(topic.cuda_streams, _r if isinstance(_r, Unavailable) else gui.facts(_r))


@app.cell
def _(Unavailable, gui, topic):
    _r = gui.run(topic.cuda_graphs)
    gui.demo(topic.cuda_graphs, _r if isinstance(_r, Unavailable) else gui.facts(_r))


@app.cell
def _(Unavailable, gui, topic):
    _r = gui.run(topic.cuda_tools)
    gui.demo(topic.cuda_tools, _r if isinstance(_r, Unavailable) else gui.facts(_r))


@app.cell
def _(Unavailable, gui, topic):
    _r = gui.run(topic.cuda_memory_history)
    gui.demo(topic.cuda_memory_history, _r if isinstance(_r, Unavailable) else gui.facts(_r))


@app.cell
def _(Unavailable, gui, topic):
    _r = gui.run(topic.mps_backend)
    gui.demo(topic.mps_backend, _r if isinstance(_r, Unavailable) else gui.facts(_r))


@app.cell
def _(Unavailable, gui, topic):
    _r = gui.run(topic.xpu_backend)
    gui.demo(topic.xpu_backend, _r if isinstance(_r, Unavailable) else gui.facts(_r))


@app.cell
def _(gui, topic):
    gui.demo(
        topic.gpu_backend_switches,
        gui.facts(gui.run(topic.gpu_backend_switches)),
        note="The full table of GPU backend flags and what each one trades is in core/40.",
    )


if __name__ == "__main__":
    app.run()
