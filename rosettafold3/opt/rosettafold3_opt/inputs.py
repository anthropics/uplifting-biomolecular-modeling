"""Load and validate RoseTTAFold3 input JSON, and write items for `rf3 fold`.

A file holds one item or a list of items, which are passed through unchanged.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List


class InputError(ValueError):
    pass


def load(path: str) -> List[Dict]:
    if not os.path.isfile(path):
        raise InputError(f"input file not found: {path}")
    try:
        data = json.load(open(path, "r", encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise InputError(f"{path}: invalid JSON ({e})") from e
    items = data if isinstance(data, list) else [data]
    for i, it in enumerate(items):
        if not isinstance(it, dict) or "components" not in it:
            raise InputError(f"{path}: input {i} is missing the required 'components' list")
        if not isinstance(it["components"], list) or not it["components"]:
            raise InputError(f"{path}: input {i} ({it.get('name')}) has an empty 'components' list")
        for j, c in enumerate(it["components"]):
            if not isinstance(c, dict) or not any(
                k in c for k in ("seq", "ccd_code", "smiles", "sdf_path", "cif_path", "path")
            ):
                raise InputError(f"{path}: input {i} component {j} has no seq, ccd_code, smiles or sdf_path")
    names = [it.get("name") for it in items]
    if len(set(names)) != len(names):
        raise InputError(f"{path}: duplicate input names {names}")
    return items


def write(items: List[Dict], path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(items, fh, indent=1)
        fh.write("\n")
    return path
