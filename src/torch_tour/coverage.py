"""Read docs/coverage.md as data.

coverage.md is written for people, but the home notebook renders it and the tests
check it against the code, so it is also parsed here. The Markdown file stays
the single source of truth: edit the file, not a copy of it.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

TOPIC_ID = re.compile(r"\b([a-z]+/\d\d)\b")


@dataclass(frozen=True)
class Row:
    """One line of a coverage table: a docs section and what covers it."""

    library: str  # "torch", "torchvision", ...
    group: str  # the "## ..." heading the table sits under
    section: str
    contents: str
    stability: str
    covered_by: tuple[str, ...]  # topic ids; empty when skipped or excluded
    status: str  # "covered" | "skipped" | "excluded"
    note: str


@dataclass(frozen=True)
class TopicRow:
    """One line of the topic index."""

    id: str
    title: str
    module: str
    needs: str
    status: str  # "planned" | "done"


@dataclass(frozen=True)
class Excluded:
    api: str
    status: str
    replacement: str
    shown_in: tuple[str, ...]


@dataclass(frozen=True)
class Coverage:
    rows: tuple[Row, ...]
    topics: tuple[TopicRow, ...]
    excluded: tuple[Excluded, ...]

    def summary(self) -> dict[str, Counter]:
        """Per library: how many sections are covered, skipped and excluded."""
        out: dict[str, Counter] = {}
        for row in self.rows:
            out.setdefault(row.library, Counter())[row.status] += 1
        return out


def find_file() -> Path:
    """Locate docs/coverage.md from an environment override, the working
    directory or the source tree (the notebooks run from the project root)."""
    override = os.environ.get("TORCH_TOUR_COVERAGE")
    starts = [Path.cwd(), Path(__file__).resolve()]
    candidates = [Path(override)] if override else []
    for start in starts:
        candidates += [parent / "docs" / "coverage.md" for parent in (start, *start.parents)]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("docs/coverage.md not found; run from the project root")


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def parse(text: str) -> Coverage:
    rows: list[Row] = []
    topics: list[TopicRow] = []
    excluded: list[Excluded] = []
    library, group, header = "torch", "", []
    in_part_two = False

    for line in text.splitlines():
        if line.startswith("# "):
            # Only "# Part 2" holds per-library tables; the Excluded and
            # not-covered sections that follow it are separate top-level parts.
            in_part_two = line.startswith("# Part 2")
        if line.startswith("## "):
            group = line[3:].strip()
            if in_part_two:
                library = group.split()[0].lower()
            header = []
            continue
        if not line.startswith("|"):
            header = [] if not line.strip() else header
            continue
        cells = _cells(line)
        if not header:
            header = cells
            continue
        if set("".join(cells)) <= set("-: "):
            continue  # the |---|---| separator

        if header[0] == "Docs section" and len(cells) == 5:
            section, contents, stability, covered, note = cells
            ids = tuple(TOPIC_ID.findall(covered))
            status = "covered" if ids else covered.split()[0].lower() if covered else "unknown"
            rows.append(
                Row(
                    library if in_part_two else "torch",
                    group,
                    section,
                    contents,
                    stability,
                    ids,
                    status,
                    note,
                )
            )
        elif header[0] == "ID" and len(cells) == 5:
            topics.append(TopicRow(cells[0], cells[1], cells[2].strip("`"), cells[3], cells[4]))
        elif header[0] == "Excluded API" and len(cells) == 4:
            excluded.append(
                Excluded(cells[0], cells[1], cells[2], tuple(TOPIC_ID.findall(cells[3])))
            )

    return Coverage(tuple(rows), tuple(topics), tuple(excluded))


def load() -> Coverage:
    return parse(find_file().read_text(encoding="utf-8"))
