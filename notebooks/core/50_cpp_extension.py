import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="core/50 · C++ extensions")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t50_cpp_extension as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    mo.md(
        "Every demo here needs a C++ compiler, and the two that build something also need "
        "`ninja`. Builds go into temporary folders under fresh names, so pressing a button "
        "again builds again instead of reusing or clashing with an earlier build."
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.toolchain, gui.facts(gui.run(topic.toolchain)))


@app.cell
def _(gui, mo):
    ie_n = mo.ui.slider(1000, 200000, step=1000, value=20000, label="elements", show_value=True)
    ie_decay = mo.ui.slider(0.0, 0.99, step=0.01, value=0.9, label="decay", show_value=True)
    ie_button = gui.run_button("Compile and run (about 20 to 60 s)")
    mo.hstack([ie_n, ie_decay, ie_button], justify="start", gap=2)
    return ie_button, ie_decay, ie_n


@app.cell
def _(Unavailable, gui, ie_button, ie_decay, ie_n, mo, topic, viz):
    _diagram = mo.mermaid(
        "flowchart LR\n"
        '    S["cpp_sources string"] --> M["main.cpp<br/>+ torch/extension.h<br/>+ pybind11 bindings"]\n'
        '    M --> N["build.ninja"] --> C["c++ -std=c++20 -fPIC ..."] --> L[".so / .pyd"]\n'
        '    L --> P["Python module<br/>module.decayed_sum(x, decay)"]'
    )
    if ie_button.value:
        _res = gui.run(topic.inline_extension, n=ie_n.value, decay=ie_decay.value)
        if isinstance(_res, Unavailable):
            _out = _res
        else:
            _out = mo.vstack(
                [
                    gui.figure(
                        viz.bar_chart(
                            {
                                "C++ (load_inline)": _res["C++ call (us)"],
                                "Python loop": _res["Python loop (us)"],
                            },
                            ylabel="microseconds per call (best of 5)",
                            title=f"decayed sum over {ie_n.value} values",
                        )
                    ),
                    gui.facts(_res),
                ]
            )
    else:
        _out = mo.md("*Press the button to run this demo.*")
    gui.demo(
        topic.inline_extension,
        mo.vstack([_diagram, _out]),
        note="Timings are measured on whatever else the machine is doing and are only indicative. The C++ result equals the Python result exactly: same operations on doubles, in the same order.",
    )


@app.cell
def _(gui, mo):
    co_decay = mo.ui.slider(0.0, 1.0, step=0.05, value=0.5, label="decay", show_value=True)
    co_new = mo.ui.switch(value=True, label="also load it in a new process")
    co_button = gui.run_button("Build the operator (about 10 s)")
    mo.hstack([co_decay, co_new, co_button], justify="start", gap=2)
    return co_button, co_decay, co_new


@app.cell
def _(Unavailable, co_button, co_decay, co_new, gui, mo, topic):
    _diagram = mo.mermaid(
        "flowchart LR\n"
        '    F["decayed_sum.cpp<br/>TORCH_LIBRARY + TORCH_LIBRARY_IMPL"] -- "load(..., is_python_module=False)" --> L["shared library"]\n'
        '    L -- "torch.ops.load_library(path)" --> D["dispatcher"]\n'
        '    D --> O["torch.ops.&lt;namespace&gt;.decayed_sum"]'
    )
    if co_button.value:
        _res = gui.run(
            topic.custom_operator, decay=co_decay.value, check_in_new_process=co_new.value
        )
        _out = _res if isinstance(_res, Unavailable) else gui.facts(_res)
    else:
        _out = mo.md("*Press the button to run this demo.*")
    gui.demo(topic.custom_operator, mo.vstack([_diagram, _out]))


@app.cell
def _(gui, mo, topic):
    _out = gui.run(topic.setup_py_route)
    gui.demo(
        topic.setup_py_route,
        mo.vstack(
            [
                gui.facts(
                    {_k: _v for _k, _v in _out.items() if _k not in ("setup.py", "pyproject.toml")}
                ),
                mo.md(f"```python\n{_out['setup.py']}\n```"),
                mo.md(f"```toml\n{_out['pyproject.toml']}\n```"),
            ]
        )
        if isinstance(_out, dict)
        else _out,
        note="`pip install .` (or `python -m build`) then compiles the extension once, and the wheel carries the binary.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.platform_requirements, gui.table(gui.run(topic.platform_requirements)))


if __name__ == "__main__":
    app.run()
