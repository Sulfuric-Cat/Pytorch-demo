import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="torch-tour · home")


@app.cell
def _():
    import marimo as mo

    from torch_tour import coverage, gui, registry

    return coverage, gui, mo, registry


@app.cell
def _(mo):
    mo.md("""
    # torch-tour

    PyTorch 2.15 and its official libraries, one runnable topic at a time.
    Every topic shows the code next to what it produces, with controls to change the inputs.

    - **Part 1, Core**: everything in the `torch` package.
    - **Part 2, Ecosystem**: torchvision, torchaudio, torchcodec, torchdata, torchao,
      tensordict, TorchRL, torchrec, ExecuTorch, Captum and Opacus.

    Links below open a topic when this folder is served as a whole:
    `uv run marimo run notebooks` to view, or `uv run marimo edit notebooks` to study with the cells editable.
    To open one topic alone: `uv run marimo edit notebooks/core/01_tensor_creation.py`.
    """)


@app.cell
def _(gui, mo):
    mo.accordion({"This machine: versions, devices and what can run here": gui.environment()})


@app.cell
def _(coverage, registry):
    cov = coverage.load()
    built = {entry.topic.id: entry for entry in registry.all_topics()}
    groups = list(dict.fromkeys(row.id.split("/")[0] for row in cov.topics))
    return built, cov, groups


@app.cell
def _(built, cov, groups, mo):
    def _topic_table(group: str) -> mo.Html:
        lines = ["| | Topic | Needs | Status |", "|:---|:---|:---|:---|"]
        for row in cov.topics:
            if row.id.split("/")[0] != group:
                continue
            entry = built.get(row.id)
            # `?file=` is how marimo addresses a notebook inside a served folder.
            title = f"[{row.title}](?file={entry.notebook})" if entry else row.title
            status = "ready" if entry else "planned"
            lines.append(f"| `{row.id}` | {title} | {row.needs} | {status} |")
        return mo.md("\n".join(lines))

    _ready = len(built)
    mo.vstack(
        [
            mo.md(f"## Topics\n\n{_ready} of {len(cov.topics)} topics are built so far."),
            mo.ui.tabs({group: _topic_table(group) for group in groups}),
        ]
    )


@app.cell
def _(cov, mo):
    _summary = cov.summary()
    _lines = ["| Library | Sections | Covered | Skipped | Excluded |", "|:---|:---|:---|:---|:---|"]
    for _lib, _counts in _summary.items():
        _total = sum(_counts.values())
        _lines.append(
            f"| {_lib} | {_total} | {_counts['covered']} | {_counts['skipped']} | {_counts['excluded']} |"
        )
    mo.md(
        "## Coverage\n\n"
        "One row per section of each official API reference, from `docs/coverage.md`. "
        "*Skipped* rows need hardware or services this project cannot assume; "
        "*excluded* rows are deprecated APIs, listed with their replacement further down.\n\n"
        + "\n".join(_lines)
    )


@app.cell
def _(cov, mo):
    _libraries = list(dict.fromkeys(row.library for row in cov.rows))
    library = mo.ui.dropdown(["all", *_libraries], value="all", label="library")
    status = mo.ui.dropdown(["all", "covered", "skipped", "excluded"], value="all", label="status")
    stability = mo.ui.dropdown(
        [
            "all",
            "stable",
            "beta",
            "prototype",
            "alpha",
            "experimental",
            "maintenance",
            "legacy",
            "deprecated",
        ],
        value="all",
        label="stability",
    )
    search = mo.ui.text(placeholder="for example: sparse", label="contains")
    mo.hstack([library, status, stability, search], justify="start", gap=1.5)
    return library, search, stability, status


@app.cell
def _(cov, gui, library, mo, search, stability, status):
    def _keep(row) -> bool:
        needle = search.value.strip().lower()
        return (
            (library.value == "all" or row.library == library.value)
            and (status.value == "all" or row.status == status.value)
            and (stability.value == "all" or stability.value in row.stability)
            and (not needle or needle in f"{row.section} {row.contents} {row.note}".lower())
        )

    _rows = [
        {
            "library": row.library,
            "docs section": row.section,
            "contents": row.contents.replace("`", ""),
            "stability": row.stability,
            "covered by": ", ".join(row.covered_by) or row.status,
            "note": row.note.replace("`", ""),
        }
        for row in cov.rows
        if _keep(row)
    ]
    mo.vstack([mo.md(f"{len(_rows)} of {len(cov.rows)} sections"), gui.table(_rows, page_size=15)])


@app.cell
def _(cov, gui, mo):
    _rows = [
        {
            "excluded API": item.api.replace("`", ""),
            "status": item.status,
            "use instead": item.replacement.replace("`", ""),
            "shown in": ", ".join(item.shown_in),
        }
        for item in cov.excluded
    ]
    mo.vstack(
        [
            mo.md(
                "## Excluded: deprecated or legacy APIs\n\nNot demonstrated. Each has a replacement that is."
            ),
            gui.table(_rows, page_size=25),
        ]
    )


if __name__ == "__main__":
    app.run()
