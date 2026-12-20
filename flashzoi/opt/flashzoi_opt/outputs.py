"""Write `pred` outputs: per-item .npy arrays and rows.jsonl."""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np

ROWS_FILE = "rows.jsonl"
PROOF_KEY = "stock_env_proof"  # Manifest key under which stock_pred.py records its environment check.


def sha256_array(y: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(y).tobytes()).hexdigest()


def item_path(out_dir: str, item: str) -> str:
    return os.path.join(out_dir, f"{item}.npy")


def write_item(out_dir: str, item: str, y: np.ndarray) -> dict:
    """Save the array atomically and return its `rows.jsonl` fields."""
    os.makedirs(out_dir, exist_ok=True)
    y = np.ascontiguousarray(y)
    p = item_path(out_dir, item)
    with open(p + ".tmp", "wb") as fh:  # Write to a .tmp file first so partial files never look like results.
        np.save(fh, y)
    os.replace(p + ".tmp", p)
    # Same row fields as stock_pred.py. The caller adds `tracks`, `wall_s` and `ok`.
    return {"item": item, "shape": list(y.shape), "dtype": str(y.dtype)}


def append_row(out_dir: str, row: dict) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, ROWS_FILE), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")
        fh.flush()


def read_rows(out_dir: str) -> list:
    p = os.path.join(out_dir, ROWS_FILE)
    if not os.path.isfile(p):
        return []
    return [json.loads(ln) for ln in open(p, encoding="utf-8") if ln.strip()]


def write_json(out_dir: str, name: str, obj) -> str:
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, name)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=str)
        fh.write("\n")
    os.replace(tmp, p)
    return p
