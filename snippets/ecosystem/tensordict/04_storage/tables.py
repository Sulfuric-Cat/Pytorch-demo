"""Tables: pandas, CSV and JSON

From torch-tour tensordict/04, Memory-mapped storage and import/export. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t04_storage.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import tensordict
import torch


def tables(rows: int = 4) -> dict[str, Any]:
    """One column per entry, one row per batch element; strings become non-tensor entries.

    Text formats do not keep dtypes: float32 comes back from CSV as float64
    and from JSON as int64 when every value is whole. Cast after loading, or
    keep data in memmap files when the dtypes matter.
    """
    td = tensordict.TensorDict(
        x=torch.arange(float(rows)), label=torch.arange(rows) % 2, batch_size=[rows]
    )
    # A list becomes a NonTensorStack: one string per row, a text column in pandas.
    td["name"] = [f"item{i}" for i in range(rows)]
    df = td.to_pandas()
    from_df = tensordict.from_pandas(df, auto_batch_size=True)
    out: dict[str, Any] = {
        "to_pandas() columns and dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "from_pandas: x dtype": str(from_df["x"].dtype),
    }
    with tempfile.TemporaryDirectory() as tmp:
        csv, js = Path(tmp) / "t.csv", Path(tmp) / "t.json"
        td.to_csv(csv)
        td.to_json(js)
        out["CSV text"] = csv.read_text().strip().splitlines()[:3]
        out["JSON text"] = js.read_text()[:80] + "..."
        from_csv = tensordict.from_csv(csv, auto_batch_size=True)
        from_json = tensordict.from_json(js, auto_batch_size=True)
    out["x dtype: original / CSV / JSON"] = (
        str(td["x"].dtype),
        str(from_csv["x"].dtype),
        str(from_json["x"].dtype),
    )
    out["name column comes back as"] = type(from_csv["name"]).__name__
    nested = tensordict.TensorDict(a={"b": torch.zeros(2)}, batch_size=[2])
    try:
        nested.to_pandas()
    except ValueError as err:
        out["to_pandas() of a nested tensordict"] = f"ValueError: {err}"
    out["to_pandas(separator='.') columns"] = list(nested.to_pandas(separator=".").columns)
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(tables())
