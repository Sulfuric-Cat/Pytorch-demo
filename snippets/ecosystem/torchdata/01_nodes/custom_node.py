"""Writing a node: a filter

From torch-tour torchdata/01, torchdata.nodes. Runs on its own; needs torchdata.

Generated from src/torch_tour/ecosystem/torchdata/t01_nodes.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torchdata.nodes as tn


def custom_node(n: int = 20, divisor: int = 3) -> dict[str, Any]:
    """A node implements reset(initial_state), next() and get_state().

    The docs site (built from the main branch) lists a Filter node that the
    0.11 release does not have, which makes it a good first node to write.
    get_state must contain enough to resume: here, the source's own state.
    """

    class KeepIf(tn.BaseNode):
        SOURCE_KEY = "source"

        def __init__(self, source: Any, predicate: Any) -> None:
            super().__init__()
            self.source, self.predicate = source, predicate

        def reset(self, initial_state: dict | None = None) -> None:
            # Required: BaseNode.reset marks the node as initialised.
            super().reset(initial_state)
            self.source.reset(None if initial_state is None else initial_state[self.SOURCE_KEY])

        def next(self) -> Any:
            # StopIteration from the source ends this node too.
            while True:
                item = next(self.source)
                if self.predicate(item):
                    return item

        def get_state(self) -> dict:
            return {self.SOURCE_KEY: self.source.state_dict()}

    loader = tn.Loader(KeepIf(tn.IterableWrapper(range(n)), lambda x: x % divisor == 0))
    it = iter(loader)
    head = [next(it), next(it)]
    state = loader.state_dict()
    rest = list(it)
    resumed = tn.Loader(KeepIf(tn.IterableWrapper(range(n)), lambda x: x % divisor == 0))
    # load_state_dict applies to the next iteration of the new loader only.
    resumed.load_state_dict(state)
    after = list(resumed)
    return {
        "first two": head,
        "state_dict after two": state,
        "rest": rest,
        "a new loader resumed from the state": after,
        "resume gives exactly the rest": after == rest,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(custom_node())
