"""Check one topic on its own: module, demos and notebook.

The test suite discovers every topic at once, which is right for CI but awkward
while a topic is being written next to others that are still in progress. This
tool loads a single topic and applies the same rules as the tests.

Usage:
    uv run python tools/check_topic.py core/02
    uv run python tools/check_topic.py core/02 core/03 --no-notebook
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))


def find_module(topic_id: str) -> str:
    group, number = topic_id.split("/")
    folder = ROOT / "src" / "torch_tour" / ("core" if group == "core" else f"ecosystem/{group}")
    matches = sorted(folder.glob(f"t{number}_*.py"))
    if len(matches) != 1:
        raise SystemExit(
            f"{topic_id}: expected exactly one t{number}_*.py in {folder}, found {len(matches)}"
        )
    package = "torch_tour.core" if group == "core" else f"torch_tour.ecosystem.{group}"
    return f"{package}.{matches[0].stem}"


def check(topic_id: str, run_notebook: bool = True) -> list[str]:
    import torch

    from audit_api import exists_in_package
    from torch_tour import registry
    from torch_tour.env import Unavailable, missing

    problems: list[str] = []
    module_name = find_module(topic_id)
    module = importlib.import_module(module_name)
    topic = getattr(module, "TOPIC", None)
    if topic is None:
        return [f"{module_name} has no TOPIC"]
    entry = registry.TopicEntry(topic=topic, module_name=module_name)

    if topic.id != topic_id:
        problems.append(f"TOPIC.id is {topic.id!r}, file says {topic_id!r}")
    if not (module.__doc__ and "Docs:" in module.__doc__):
        problems.append("module docstring must contain a 'Docs:' line with links")
    if re.search(r"^\s*(import|from)\s+marimo\b", inspect.getsource(module), re.M):
        problems.append("topic modules must not import marimo")
    names = [api.name for api in topic.apis]
    if len(set(names)) != len(names):
        problems.append(
            f"duplicate Api entries: {sorted({n for n in names if names.count(n) > 1})}"
        )
    if not names:
        problems.append("TOPIC.apis is empty")

    demos = entry.demos()
    if not demos:
        problems.append("no @demo functions")
    helpers = [
        obj
        for obj in vars(module).values()
        if (inspect.isfunction(obj) or inspect.isclass(obj)) and obj.__module__ == module_name
    ]
    code = "\n".join(inspect.getsource(obj) for obj in helpers)
    for api in topic.apis:
        if not re.search(rf"\b{re.escape(api.name.split('.')[-1])}\b", code):
            problems.append(f"Api {api.name} is listed but not used in the code")
        if not exists_in_package(api.name):
            problems.append(f"Api {api.name} does not exist in the installed packages")

    state = (torch.get_default_dtype(), torch.get_num_threads(), torch.is_grad_enabled())
    print(f"\n{topic.id} · {topic.title}  ({len(demos)} demos, {len(names)} APIs)")
    for fn in demos:
        info = fn.__demo__
        if not fn.__doc__:
            problems.append(f"{fn.__name__}: missing docstring")
        if "#" not in registry.source(fn):
            problems.append(f"{fn.__name__}: no comments explaining why")
        gap = missing(*topic.requires, *info.requires)
        if gap is not None:
            print(f"  skip  {fn.__name__}: {gap.reason}")
            continue
        start = time.perf_counter()
        try:
            result = fn(**info.fast)
            if inspect.isgenerator(result):
                result = list(result)
                if not result:
                    problems.append(f"{fn.__name__}: streaming demo yielded nothing")
        except Unavailable as err:
            print(f"  skip  {fn.__name__}: {err}")
            continue
        except Exception as err:
            problems.append(f"{fn.__name__}: raised {type(err).__name__}: {str(err)[:300]}")
            continue
        seconds = time.perf_counter() - start
        flag = ""
        if seconds > 2 and not info.slow:
            flag = "  <-- over 2 s: speed it up, give it `fast=` arguments, or mark slow=True"
        print(f"  ok    {fn.__name__}: {seconds:.2f}s{flag}")
        if result is None:
            problems.append(f"{fn.__name__}: returned None")
        now = (torch.get_default_dtype(), torch.get_num_threads(), torch.is_grad_enabled())
        if now != state:
            problems.append(f"{fn.__name__}: left global torch state changed {state} -> {now}")
            torch.set_default_dtype(state[0])
            torch.set_num_threads(state[1])
            torch.set_grad_enabled(state[2])
        if torch.tensor(1.0).device.type != "cpu":
            problems.append(f"{fn.__name__}: left the default device on an accelerator")
            torch.set_default_device("cpu")

    notebook = ROOT / "notebooks" / entry.notebook
    if not notebook.is_file():
        problems.append(f"missing notebook {entry.notebook}")
    elif run_notebook:
        start = time.perf_counter()
        try:
            spec = importlib.util.spec_from_file_location(f"notebook_{notebook.stem}", notebook)
            nb = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(nb)
            outputs, _defs = nb.app.run()
            if not outputs:
                problems.append("notebook produced no output")
            print(f"  ok    notebook {entry.notebook}: {time.perf_counter() - start:.2f}s")
        except BaseException as err:
            problems.append(f"notebook raised {type(err).__name__}: {str(err)[:400]}")
    # Ecosystem tests live under tests/ecosystem/<library>/ so that the test package
    # is never importable under the library's own name.
    test_dir = (
        ROOT / "tests" / (topic.group if topic.group == "core" else f"ecosystem/{topic.group}")
    )
    test_file = test_dir / f"test_t{topic.number:02d}.py"
    if not test_file.is_file():
        problems.append(f"missing {test_file.relative_to(ROOT)}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("topics", nargs="+", help="topic ids such as core/02")
    parser.add_argument("--no-notebook", action="store_true", help="do not run the notebook")
    args = parser.parse_args()
    failed = 0
    for topic_id in args.topics:
        problems = check(topic_id, run_notebook=not args.no_notebook)
        for problem in problems:
            print(f"  FAIL  {problem}")
        failed += bool(problems)
    print(f"\n{len(args.topics) - failed} of {len(args.topics)} topics pass")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
