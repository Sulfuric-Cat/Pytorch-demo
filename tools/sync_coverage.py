"""Set the Status column of the topic index in docs/coverage.md from the code.

A topic is `done` when its module exists in the registry, `planned` otherwise.
Run after adding topics:  uv run python tools/sync_coverage.py
Only some topics (others may still be in progress):  ... sync_coverage.py core/14 core/15
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from torch_tour import registry  # noqa: E402


def _entries(ids: list[str]) -> dict[str, registry.TopicEntry]:
    if not ids:
        return {entry.topic.id: entry for entry in registry.all_topics()}
    # Import only the named topics, so half-written modules elsewhere are not touched.
    import importlib

    from check_topic import find_module

    out = {}
    for topic_id in ids:
        name = find_module(topic_id)
        out[topic_id] = registry.TopicEntry(
            topic=importlib.import_module(name).TOPIC, module_name=name
        )
    return out


def main() -> int:
    path = ROOT / "docs" / "coverage.md"
    ids = sys.argv[1:]
    built = _entries(ids)
    changed, problems = 0, []
    lines = path.read_text("utf-8").splitlines()
    for i, line in enumerate(lines):
        match = re.match(
            # Cells may be empty ("| |"), so the spaces around each value are optional.
            r"^\|\s*([a-z]+/\d\d)\s*\|\s*(.*?)\s*\|\s*`(.*?)`\s*\|\s*(.*?)\s*\|\s*(planned|done)\s*\|$",
            line,
        )
        if not match:
            continue
        topic_id, title, module, needs, status = match.groups()
        if ids and topic_id not in ids:
            continue
        entry = built.get(topic_id)
        wanted = "done" if entry else "planned"
        if entry:
            # The index is the contract: report drift instead of silently rewriting titles.
            if entry.topic.title != title:
                problems.append(
                    f"{topic_id}: title is {entry.topic.title!r}, coverage.md says {title!r}"
                )
            if not entry.module_name.endswith(module):
                problems.append(
                    f"{topic_id}: module is {entry.module_name}, coverage.md says {module}"
                )
        if wanted != status:
            lines[i] = f"| {topic_id} | {title} | `{module}` | {needs} | {wanted} |".replace(
                "|  |", "| |"
            )
            changed += 1
    path.write_text("\n".join(lines) + "\n", "utf-8")
    print(f"{len(built)} topics built, {changed} status cells updated")
    for problem in problems:
        print("MISMATCH " + problem)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
