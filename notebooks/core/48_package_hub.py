import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="core/48 · Packaging and hub")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t48_package_hub as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    mo.md(
        "The demos write a three-module project, `tinymodels`, into a temporary folder: "
        "`net.py` defines `TinyNet`, which imports `helpers.py` (needed) and `debugtools.py` "
        "(only for debugging). The project is importable only while the package is written, "
        "then it disappears again, so loading the package later cannot fall back on it."
    )


@app.cell
def _(mo):
    ex_action = mo.ui.dropdown(
        ["mock", "intern", "deny"], value="mock", label="rule for tinymodels.debugtools"
    )
    ex_hidden = mo.ui.slider(2, 64, value=8, label="hidden units", show_value=True)
    mo.hstack([ex_action, ex_hidden], justify="start", gap=2)
    return ex_action, ex_hidden


@app.cell
def _(Unavailable, ex_action, ex_hidden, gui, mo, topic, viz):
    _out = gui.run(topic.export_package, debug_action=ex_action.value, hidden=ex_hidden.value)
    if isinstance(_out, Unavailable) or "PackagingError" in _out:
        _view = _out if isinstance(_out, Unavailable) else gui.facts(_out)
    else:
        _kinds = {
            **{_m: "extern" for _m in _out["externed"]},
            **{_m: "intern" for _m in _out["interned"]},
            **{_m: "mock" for _m in _out["mocked"]},
        }
        _view = mo.vstack(
            [
                mo.md("**Dependency graph** (blue: interned, grey: externed, orange: mocked)"),
                mo.mermaid(viz.perf.dot_to_mermaid(_out["dependency_graph_string()"], _kinds)),
                mo.hstack(
                    [
                        mo.vstack(
                            [mo.md("**file_structure()**"), mo.plain_text(_out["file_structure()"])]
                        ),
                        gui.facts(
                            {
                                _k: _v
                                for _k, _v in _out.items()
                                if _k
                                not in (
                                    "dependency_graph_string()",
                                    "file_structure()",
                                    "framework files",
                                    "hooks, in call order",
                                )
                            }
                        ),
                    ],
                    widths=[1, 2],
                    align="start",
                ),
                mo.md("**Hooks, in call order** (they run inside `close()`)"),
                mo.plain_text("\n".join(_out["hooks, in call order"])),
            ]
        )
    gui.demo(
        topic.export_package,
        _view,
        note="Nodes in angle brackets are pickles saved with `save_pickle`. Switch the rule to `intern` and the debugging module ships, together with its own import of `pdb`; switch it to `deny` and the export stops with a `PackagingError` that names the import path.",
    )


@app.cell
def _(mo):
    ip_hidden = mo.ui.slider(2, 64, value=8, label="hidden units", show_value=True)
    ip_seed = mo.ui.number(0, 1000, value=0, label="seed")
    mo.hstack([ip_hidden, ip_seed], justify="start", gap=2)
    return ip_hidden, ip_seed


@app.cell
def _(gui, ip_hidden, ip_seed, mo, topic):
    _diagram = mo.mermaid(
        "flowchart LR\n"
        '    E["your environment<br/>tinymodels.net.TinyNet"] -- "save_pickle" --> Z[("package.pt")]\n'
        '    Z -- "PackageImporter #1" --> A["&lt;torch_package_N&gt;.tinymodels.net.TinyNet"]\n'
        '    Z -- "PackageImporter #2" --> B["&lt;torch_package_N+1&gt;.tinymodels.net.TinyNet"]'
    )
    gui.demo(
        topic.import_package,
        mo.vstack(
            [
                _diagram,
                gui.facts(
                    gui.run(topic.import_package, hidden=ip_hidden.value, seed=ip_seed.value)
                ),
            ]
        ),
        note="Three classes with the same source and three different class objects: one per module system. The model still computes the same outputs.",
    )


@app.cell
def _(mo):
    pe_debug = mo.ui.switch(value=False, label="PackageExporter(debug=True)")
    pe_debug
    return (pe_debug,)


@app.cell
def _(gui, pe_debug, topic):
    gui.demo(
        topic.packaging_errors,
        gui.table(gui.run(topic.packaging_errors, debug=pe_debug.value)),
        note="With `debug=True` the error message itself contains the path that pulled each broken module in; `find_first_use_of_broken_modules` gives the same paths as data either way.",
    )


@app.cell
def _(mo):
    pt_pattern = mo.ui.dropdown(
        ["torch", "torch.*", "torch.**", "torch*.**", "**", "*.models"],
        value="torch.*",
        label="pattern",
    )
    pt_pattern
    return (pt_pattern,)


@app.cell
def _(gui, mo, pt_pattern, topic):
    _out = gui.run(topic.package_tools, pattern=pt_pattern.value)
    _key = f"GlobGroup({pt_pattern.value!r}).matches"
    gui.demo(
        topic.package_tools,
        mo.vstack(
            [
                gui.table([{"module": _m, "matches": _hit} for _m, _hit in _out[_key].items()]),
                gui.facts({_k: _v for _k, _v in _out.items() if _k != _key}),
            ]
        ),
        note="`all_paths` fails in torch 2.15 for ordinary module names, because it iterates over the characters of each name. Until that is fixed, `get_rdeps` and the full graph are the working tools.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.package_sharp_edges, gui.table(gui.run(topic.package_sharp_edges)))


@app.cell
def _(mo):
    hl_hidden = mo.ui.slider(
        2, 64, value=8, label="hidden (passed to the entrypoint)", show_value=True
    )
    hl_hidden
    return (hl_hidden,)


@app.cell
def _(gui, hl_hidden, mo, topic):
    _diagram = mo.mermaid(
        "flowchart LR\n"
        '    L["hub.load(dir, source=&quot;local&quot;)"] --> H["hubconf.py<br/>tiny_mlp(hidden)"]\n'
        '    G["hub.list / help / load<br/>&quot;demo/tinyhub:main&quot;"] --> C["get_dir()/demo_tinyhub_main<br/>(cache, no download)"]\n'
        "    C --> H\n"
        '    H --> M["tinyhub_models.mlp"]'
    )
    gui.demo(
        topic.hub_local_repo,
        mo.vstack([_diagram, gui.facts(gui.run(topic.hub_local_repo, hidden=hl_hidden.value))]),
        note="On a real `owner/repo` that is not cached yet, hub downloads a zip of the branch from GitHub into the same folder layout.",
    )


@app.cell
def _(mo):
    hw_n = mo.ui.slider(1, 10, value=4, label="weights in the checkpoint", show_value=True)
    hw_n
    return (hw_n,)


@app.cell
def _(gui, hw_n, topic):
    gui.demo(
        topic.hub_weights_cache,
        gui.facts(gui.run(topic.hub_weights_cache, n=hw_n.value)),
        note="The same code fetches over HTTPS when the URL starts with `https://`; the cache folder is `get_dir()/checkpoints` unless `model_dir` says otherwise.",
    )


@app.cell
def _(gui, mo):
    hd_switch = mo.ui.switch(value=False, label="allow a 5 MB download")
    hd_button = gui.run_button("Download")
    mo.hstack([hd_switch, hd_button], justify="start", gap=2)
    return hd_button, hd_switch


@app.cell
def _(Unavailable, gui, hd_button, hd_switch, mo, topic):
    if hd_button.value:
        _res = gui.run(topic.hub_download, download=hd_switch.value)
        _out = _res if isinstance(_res, Unavailable) else gui.facts(_res)
    else:
        _out = mo.md("*Switch downloading on, then press the button.*")
    gui.demo(topic.hub_download, _out)


if __name__ == "__main__":
    app.run()
