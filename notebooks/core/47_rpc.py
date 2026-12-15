import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="core/47 · RPC framework")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t47_rpc as topic
    from torch_tour.env import Unavailable, missing

    def on_workers(output, *workers):
        """The demo function only launches processes; the code that matters runs
        inside them, so show it under the output."""
        code = mo.vstack([gui.code(worker) for worker in workers])
        return mo.vstack([output, mo.accordion({"Code that runs in the workers": code})])

    def gated(button, fn, render, *workers, **kwargs):
        """Starting RPC workers takes a few seconds, so it waits for the button."""
        if not button.value:
            return on_workers(mo.md("*Press the button to start the workers.*"), *workers)
        result = gui.run(fn, **kwargs)
        if isinstance(result, Unavailable):
            return result
        return on_workers(render(result), *workers)

    # The whole topic needs torch.distributed.rpc (not built on Windows).
    gap = missing(*topic.TOPIC.requires)
    return Unavailable, gap, gated, gui, mo, on_workers, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gap, gui):
    gui.unavailable(gap) if gap is not None else None


@app.cell
def _(gui):
    calls_button = gui.run_button("Start two workers and call")
    calls_button
    return (calls_button,)


@app.cell
def _(calls_button, gated, gui, mo, topic, viz):
    def _show(_c):
        return mo.vstack(
            [
                mo.mermaid(viz.distributed.rpc_sequence(_c["sequence"])),
                gui.table(_c["calls"]),
                gui.facts({_k: _v for _k, _v in _c.items() if _k not in ("calls", "sequence")}),
            ]
        )

    gui.demo(
        topic.rpc_calls,
        gated(
            calls_button,
            topic.rpc_calls,
            _show,
            topic.calls_worker,
            topic.Counter,
            topic.read_owned_counter,
            topic.add_then_scale,
        ),
        note="Notes in the diagram are answered on worker 0 from what the RRef already knows; arrows are messages. `rpc_async` returns the C++ class `torch._C.Future` (printed as `torch.Future`). `torch.futures.Future` is a Python subclass of it, so `isinstance(f, torch.futures.Future)` is False, but `wait()`, `then()` and `torch.futures.wait_all` all work.",
    )


@app.cell
def _(gui, mo):
    err_sleep = mo.ui.slider(
        0.5, 3.0, step=0.5, value=1.5, label="callee sleeps (s)", show_value=True
    )
    err_timeout = mo.ui.slider(0.1, 1.0, step=0.1, value=0.5, label="timeout (s)", show_value=True)
    err_button = gui.run_button("Provoke errors")
    mo.hstack([err_sleep, err_timeout, err_button], justify="start", gap=2)
    return err_button, err_sleep, err_timeout


@app.cell
def _(err_button, err_sleep, err_timeout, gated, gui, topic):
    gui.demo(
        topic.rpc_errors,
        gated(
            err_button,
            topic.rpc_errors,
            gui.facts,
            topic.errors_worker,
            topic.refuse,
            topic.sleep_for,
            sleep=err_sleep.value,
            timeout=err_timeout.value,
        ),
        note="The callee's exception is raised again in the caller with the remote traceback in its message. A timeout only stops the caller from waiting; the callee still finishes, and the graceful shutdown waits for it.",
    )


@app.cell
def _(gui, mo):
    ps_trainers = mo.ui.slider(1, 3, value=2, label="trainers", show_value=True)
    ps_steps = mo.ui.slider(5, 60, step=5, value=30, label="steps", show_value=True)
    ps_lr = mo.ui.slider(0.02, 0.3, step=0.02, value=0.1, label="lr", show_value=True)
    ps_button = gui.run_button("Train with a parameter server")
    mo.hstack([ps_trainers, ps_steps, ps_lr, ps_button], justify="start", gap=2)
    return ps_button, ps_lr, ps_steps, ps_trainers


@app.cell
def _(
    Unavailable,
    gui,
    mo,
    on_workers,
    ps_button,
    ps_lr,
    ps_steps,
    ps_trainers,
    topic,
    viz,
):
    def _render(records):
        _steps = [_r for _r in records if _r["kind"] == "step"]
        _summary = next((_r for _r in records if _r["kind"] == "summary"), None)
        _series = {
            f"trainer on worker{_k}": [_r["loss"] for _r in _steps if _r["rank"] == _k]
            for _k in sorted({_r["rank"] for _r in _steps})
        }
        _parts = []
        if _summary is not None:
            _series["one process, all data"] = _summary["reference losses"]
        if _series:
            _parts.append(gui.figure(viz.line_chart(_series, ylabel="loss")))
        if _summary is not None:
            _parts.append(
                gui.facts(
                    {
                        _k: _v
                        for _k, _v in _summary.items()
                        if _k not in ("kind", "reference losses")
                    }
                )
            )
        return mo.vstack(_parts)

    if ps_button.value:
        try:
            _records = gui.live(
                topic.parameter_server(
                    trainers=ps_trainers.value, steps=ps_steps.value, lr=ps_lr.value
                ),
                _render,
                every=2 * ps_trainers.value,
                title="Parameter server",
            )
            _out = on_workers(
                _render(_records),
                topic.parameter_server_worker,
                topic.run_trainer,
                topic.ParameterServer,
            )
        except Unavailable as _err:
            _out = _err
    else:
        _out = on_workers(
            mo.md("*Press the button to start the workers.*"),
            topic.parameter_server_worker,
            topic.run_trainer,
            topic.ParameterServer,
        )
    gui.demo(
        topic.parameter_server,
        _out,
        note="Each trainer's loss is on its own data. The server waits for every trainer's gradient before it steps (with `async_execution`, so waiting costs no thread), which makes the result equal to full-batch SGD on all the data. The target is weight (2, -3) and bias 1.",
    )


@app.cell
def _(gui, mo):
    ag_steps = mo.ui.slider(2, 60, step=2, value=20, label="steps", show_value=True)
    ag_lr = mo.ui.slider(0.05, 0.5, step=0.05, value=0.2, label="lr", show_value=True)
    ag_button = gui.run_button("Train across two workers")
    mo.hstack([ag_steps, ag_lr, ag_button], justify="start", gap=2)
    return ag_button, ag_lr, ag_steps


@app.cell
def _(ag_button, ag_lr, ag_steps, gated, gui, mo, topic, viz):
    def _show(_a):
        return mo.vstack(
            [
                gui.figure(
                    viz.line_chart(
                        {
                            "body on worker0, head on worker1": _a["losses"],
                            "one process": _a["reference losses"],
                        },
                        ylabel="loss",
                    )
                ),
                gui.facts({_k: _v for _k, _v in _a.items() if "losses" not in _k}),
            ]
        )

    gui.demo(
        topic.distributed_autograd,
        gated(
            ag_button,
            topic.distributed_autograd,
            _show,
            topic.autograd_worker,
            topic.Head,
            topic.head_loss,
            steps=ag_steps.value,
            lr=ag_lr.value,
        ),
        note="The two curves lie on top of each other: distributed autograd computes the same gradients, and DistributedOptimizer applies them where the parameters live. The workers print a DeprecationWarning: DistributedOptimizer builds TorchScript functional optimizers internally.",
    )


if __name__ == "__main__":
    app.run()
