"""marimo helpers shared by every notebook.

This is the only package that imports marimo. Topic modules return data; the
functions here turn that data into what the reader sees, so all notebooks look
and behave the same and stay a few lines per demo.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import marimo as mo
import torch

from torch_tour import registry
from torch_tour.env import Capability, Unavailable, capability, environment_report, missing
from torch_tour.registry import Topic

_BADGE = {
    "stable": "#009E73",
    "beta": "#E69F00",
    "prototype": "#D55E00",
    "alpha": "#D55E00",
    "experimental": "#D55E00",
    "maintenance": "#999999",
}


def badge(stability: str) -> str:
    """A small colored label; the text carries the meaning, the color only helps scanning."""
    color = _BADGE.get(stability, "#999999")
    return (
        f'<span style="border:1px solid {color};color:{color};border-radius:4px;'
        f'padding:0 5px;font-size:0.75em;white-space:nowrap">{stability}</span>'
    )


def topic_header(topic: Topic) -> mo.Html:
    """Title, summary, requirements and the list of APIs with doc links."""
    apis = "\n".join(
        f"| [`{api.name}`]({api.link}) | {badge(api.stability)} |" for api in topic.apis
    )
    parts = [f"# {topic.id} · {topic.title}", topic.summary]
    gap = missing(*topic.requires) if topic.requires else None
    if gap is not None:
        parts.append(f"> **Not available on this machine.** {gap.reason} {gap.fix}")
    body = mo.md("\n\n".join(parts))
    table = mo.md(f"| API | Stability |\n|:---|:---|\n{apis}")
    extra = [mo.md("\n".join(f"- <{url}>" for url in topic.docs))] if topic.docs else []
    return mo.vstack(
        [
            body,
            mo.accordion({f"APIs in this topic ({len(topic.apis)})": mo.vstack([table, *extra])}),
        ]
    )


def figure(fig: Any, dpi: int = 144) -> mo.Html:
    """Render a matplotlib Figure as a crisp PNG.

    The figures come from `Figure()` rather than pyplot, so they are rendered
    explicitly here instead of relying on pyplot's "current figure".
    """
    import io

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi)
    width = int(fig.get_figwidth() * 96)  # show at screen size; the extra dpi is for sharpness
    return mo.image(buffer.getvalue(), width=width)


def code(fn: Callable) -> mo.Html:
    """The demo's source, highlighted. Shown in both `marimo edit` and `marimo run`."""
    return mo.md(f"```python\n{registry.source(fn)}\n```")


def unavailable(err: Unavailable | Capability) -> mo.Html:
    """A feature that cannot run here: say why and what would enable it."""
    reason = err.reason
    fix = err.fix
    text = f"**Skipped on this machine.** {reason}" + (f"\n\n{fix}" if fix else "")
    return mo.callout(mo.md(text), kind="warn")


def run(fn: Callable, **kwargs: Any) -> Any:
    """Call a demo. Returns its result, or an `Unavailable` instance instead of raising,
    so a notebook cell can render the reason and the rest of the notebook keeps working."""
    info = getattr(fn, "__demo__", None)
    # A topic can require something for all its demos (TOPIC.requires), on top of
    # what a single demo requires. Both are checked before anything runs.
    module = sys.modules.get(getattr(fn, "__module__", ""), None)
    topic = getattr(module, "TOPIC", None)
    needed = (*getattr(topic, "requires", ()), *(info.requires if info is not None else ()))
    try:
        gap = missing(*needed) if needed else None
        if gap is not None:
            raise Unavailable(gap.reason, gap.fix)
        return fn(**kwargs)
    except Unavailable as err:
        return err


def side_by_side(left: Any, right: Any) -> mo.Html:
    """Two equal columns that each scroll on their own.

    `minmax(0, 1fr)` lets a column become narrower than its content, so a long
    code line scrolls inside the code panel instead of pushing the output off
    the screen. Below about 900 px the columns stack.
    """
    column = '<div style="min-width:0;overflow-x:auto">{}</div>'
    return mo.Html(
        '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));'
        'gap:1.5rem;align-items:start">'
        + column.format(mo.as_html(left).text)
        + column.format(mo.as_html(right).text)
        + "</div>"
    )


def demo(fn: Callable, output: Any, note: str = "") -> mo.Html:
    """Code on the left, its output on the right, under the demo's title."""
    info = fn.__demo__  # type: ignore[attr-defined]
    rendered = unavailable(output) if isinstance(output, Unavailable) else output
    head = mo.md(f"## {info.title}" + (f"\n\n{note}" if note else ""))
    return mo.vstack([head, side_by_side(code(fn), rendered), standalone(fn)])


def standalone(fn: Callable) -> mo.Html:
    """The demo's copy-paste version from snippets/, folded away under the demo.

    It is the same code with every helper it uses inlined, so it runs as a
    script with only torch and the demo's libraries installed.
    """
    path = registry.snippet_file(fn)
    if not path.exists():
        return mo.md("")
    text = path.read_text(encoding="utf-8")
    where = path.relative_to(registry.SNIPPETS.parent).as_posix()
    label = f"Standalone version: runs on its own (`{where}`)"
    return mo.accordion({label: mo.md(f"```python\n{text}\n```")})


def gated(button: Any, what: str = "this demo") -> None:
    """Stop the cell until its run button is pressed.

    marimo re-runs cells whenever an input changes. Anything slower than about a
    second sits behind a button so that moving a slider never retriggers training.
    """
    mo.stop(not button.value, mo.md(f"*Press the button to run {what}.*"))


def run_button(label: str = "Run") -> Any:
    return mo.ui.run_button(label=label)


def live(
    steps: Iterator[Any],
    render: Callable[[list[Any]], Any],
    every: int = 10,
    title: str = "Training",
) -> list[Any]:
    """Consume a training generator, redrawing the cell output as it goes.

    `render` gets all records so far and returns what to display. Redrawing every
    step would spend more time plotting than training, hence `every`.

    A generator only starts running at its first step, so a training demo that
    needs missing hardware raises `Unavailable` here rather than in `run`. That is
    shown as the usual skip callout instead of an error.
    """
    records: list[Any] = []
    try:
        with mo.status.spinner(title=title) as spinner:
            for record in steps:
                records.append(record)
                if len(records) % every == 0:
                    spinner.update(subtitle=f"step {len(records)}")
                    mo.output.replace(render(records))
    except Unavailable as err:
        mo.output.replace(unavailable(err))
        return records
    mo.output.replace(render(records))
    return records


def table(
    rows: Sequence[Mapping[str, Any]], page_size: int = 20, selection: str | None = None
) -> Any:
    """A list of dicts as a sortable table."""
    if isinstance(rows, Unavailable):
        # Lets a notebook write gui.table(gui.run(...)) without checking first.
        return unavailable(rows)
    clean = [{k: _plain(v) for k, v in row.items()} for row in rows]
    return mo.ui.table(clean, page_size=page_size, selection=selection, show_column_summaries=False)


def facts(values: Mapping[str, Any]) -> mo.Html:
    """A dict as a two-column table, for small sets of named results."""
    if isinstance(values, Unavailable):
        return unavailable(values)
    lines = "\n".join(f"| {_cell(key)} | {_code(_plain(value))} |" for key, value in values.items())
    return mo.md(f"| | |\n|:---|:---|\n{lines}")


def _cell(text: Any) -> str:
    # A "|" would end the table cell, and a newline the table row.
    return str(text).replace("|", "\\|").replace("\n", " ")


def _code(value: Any) -> str:
    """`value` as inline code that survives backticks inside it.

    Error messages often quote names in backticks. Markdown lets a code span
    contain backticks when it is delimited by a longer run of them.
    """
    text = _cell(value)
    return f"`` {text} ``" if "`" in text else f"`{text}`"


def tensor(t: torch.Tensor, name: str = "") -> mo.Html:
    """A tensor with the three properties worth reading first: shape, dtype, device."""
    head = f"**{name}** " if name else ""
    meta = f"{head}shape `{tuple(t.shape)}` · dtype `{str(t.dtype).replace('torch.', '')}` · device `{t.device}`"
    return mo.vstack([mo.md(meta), mo.plain_text(str(t))])


def tensors(values: Mapping[str, torch.Tensor]) -> mo.Html:
    return mo.vstack([tensor(t, name) for name, t in values.items()])


def _plain(value: Any) -> Any:
    """Make a value safe to put in a table cell."""
    if isinstance(value, torch.Tensor):
        return value.item() if value.numel() == 1 else str(value.tolist())
    if isinstance(value, bool | int | str) or value is None:
        return value
    if isinstance(value, float):
        # Tables print floats with digit grouping, which turns 3.4e38 into a
        # 39-digit string. Whole numbers become ints; extremes become 1.2e+38.
        if value != value or value in (float("inf"), float("-inf")):
            return str(value)
        if value.is_integer() and abs(value) < 1e15:
            return int(value)
        if abs(value) >= 1e6 or 0 < abs(value) < 1e-3:
            return f"{value:.4g}"
        return float(f"{value:.6g}")
    return str(value)


def environment() -> mo.Html:
    """Versions, devices and capabilities of this machine."""
    report = environment_report()
    caps = [
        {
            "capability": name,
            "available": "yes" if cap.ok else "no",
            "detail": cap.detail or cap.reason,
        }
        for name, cap in report["capabilities"].items()
    ]
    libs = [
        {"library": name, "version": version or "not installed"}
        for name, version in report["libraries"].items()
    ]
    basics = {k: report[k] for k in ("python", "platform", "torch", "device", "cpu_threads")}
    return mo.vstack(
        [facts(basics), mo.hstack([table(caps), table(libs)], widths=[3, 2], align="start")]
    )


__all__ = [
    "badge",
    "capability",
    "code",
    "demo",
    "environment",
    "facts",
    "figure",
    "gated",
    "live",
    "run",
    "run_button",
    "side_by_side",
    "table",
    "tensor",
    "tensors",
    "topic_header",
    "unavailable",
]
