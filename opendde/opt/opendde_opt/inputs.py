"""Load and describe upstream query JSON files, the input to `pred`.

The format follows upstream's docs/infer_json_format.md.
"""

from __future__ import annotations

import json
import os
from opt_core import gates as _gates


sha256_file = _gates.sha256_file


def load_query(path: str) -> list[dict]:
    with open(path) as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list) or not all(isinstance(j, dict) and "sequences" in j for j in data):
        raise ValueError(f"{path}: not a valid OpenDDE query JSON (expected a list of jobs with `sequences`)")
    for j in data:
        j.setdefault("name", "")  # OpenDDE rejects an empty name. A made-up one could overwrite another job's results.
    return data


def describe_query(path: str) -> dict:
    jobs = load_query(path)
    return {
        "path": os.path.abspath(path),
        "sha256": sha256_file(path),
        "n_items": len(jobs),
        "items": [j.get("name") for j in jobs],
        "seeds": {j.get("name"): j.get("modelSeeds") for j in jobs},
    }
